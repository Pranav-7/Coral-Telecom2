// @ts-nocheck
import { MultiServerMCPClient } from '@langchain/mcp-adapters';
import { ChatOpenAI } from '@langchain/openai';
import { ChatPromptTemplate } from '@langchain/core/prompts';
import { createToolCallingAgent, AgentExecutor } from 'langchain/agents';
import { StructuredTool } from '@langchain/core/tools';
import { z } from 'zod';
import { config } from 'dotenv';
import axios from 'axios';

// Load environment variables
config();

// Set up logging
const logger = {
    info: (msg: string) => console.log(`[SIM-SWAP-AGENT] ${new Date().toISOString()} - ${msg}`),
    error: (msg: string) => console.error(`[SIM-SWAP-AGENT] ${new Date().toISOString()} - ${msg}`),
    debug: (msg: string) => console.log(`[SIM-SWAP-AGENT] ${new Date().toISOString()} - ${msg}`),
    warn: (msg: string) => console.warn(`[SIM-SWAP-AGENT] ${new Date().toISOString()} - ${msg}`)
};

// Define tool argument schemas using Zod
const SimSwapDetectionArgs = z.object({
    phone_number: z.string().describe("Phone number to check for SIM swap (e.g., '+34629255833')"),
    max_age_hours: z.number().optional().describe("Maximum age in hours to check for SIM swap (default: 2400 hours/100 days)").default(2400),
    customer_identity: z.object({
        name: z.string().optional().describe("Customer full name"),
        date_of_birth: z.string().optional().describe("Customer date of birth (YYYY-MM-DD)"),
        document_id: z.string().optional().describe("Customer ID document number"),
        address: z.string().optional().describe("Customer address"),
        email: z.string().optional().describe("Customer email")
    }).optional().describe("Customer identity details for KYC verification"),
    transaction_context: z.object({
        amount: z.number().optional().describe("Transaction amount"),
        payee_type: z.string().optional().describe("Type of payee (new/existing)"),
        channel: z.string().optional().describe("Transaction channel (mobile_app/web/atm)")
    }).optional().describe("Transaction context for fraud assessment")
});

// CAMARA API Configuration
const CAMARA_CONFIG = {
    baseUrl: process.env.CAMARA_BASE_URL || 'https://sandbox.opengateway.telefonica.com/apigateway',
    clientId: process.env.CAMARA_CLIENT_ID || 'bbda2279-2eb5-4bfb-99aa-3b4ee643f676',
    clientSecret: process.env.CAMARA_CLIENT_SECRET || '28403b51-69eb-41ca-9fb4-4a1fb5bdac42'
};

let accessTokenCache = {
    token: null as string | null,
    expires: 0,
    phoneNumber: null as string | null
};

// CAMARA API Integration Functions
async function getAuthRequestId(phoneNumber: string): Promise<string> {
    try {
        logger.debug(`Getting authorization request ID for ${phoneNumber}...`);
        
        const response = await axios.post(`${CAMARA_CONFIG.baseUrl}/bc-authorize`, 
            new URLSearchParams({
                'login_hint': `tel:${phoneNumber}`,
                'scope': 'dpv:FraudPreventionAndDetection#sim-swap'
            }), 
            {
                headers: {
                    'Content-Type': 'application/x-www-form-urlencoded'
                },
                auth: {
                    username: CAMARA_CONFIG.clientId,
                    password: CAMARA_CONFIG.clientSecret
                },
                timeout: 10000
            }
        );

        logger.debug('Auth request ID received successfully');
        return response.data.auth_req_id;
    } catch (error: any) {
        logger.error(`Error getting auth request ID: ${error.response?.data || error.message}`);
        throw new Error(`CAMARA Auth Failed: ${error.response?.data?.error_description || error.message}`);
    }
}

async function getAccessToken(authReqId: string): Promise<string> {
    try {
        logger.debug('Getting access token...');
        
        const response = await axios.post(`${CAMARA_CONFIG.baseUrl}/token`, 
            new URLSearchParams({
                'grant_type': 'urn:openid:params:grant-type:ciba',
                'auth_req_id': authReqId
            }), 
            {
                headers: {
                    'Content-Type': 'application/x-www-form-urlencoded'
                },
                auth: {
                    username: CAMARA_CONFIG.clientId,
                    password: CAMARA_CONFIG.clientSecret
                },
                timeout: 10000
            }
        );

        logger.debug('Access token received successfully');
        return response.data.access_token;
    } catch (error: any) {
        logger.error(`Error getting access token: ${error.response?.data || error.message}`);
        throw new Error(`CAMARA Token Failed: ${error.response?.data?.error_description || error.message}`);
    }
}

async function checkSimSwapStatus(phoneNumber: string, maxAgeHours: number, accessToken: string): Promise<any> {
    try {
        logger.debug(`Checking SIM swap status for ${phoneNumber}...`);
        
        const response = await axios.post(`${CAMARA_CONFIG.baseUrl}/sim-swap/v0/check`, 
            {
                phoneNumber: phoneNumber,
                maxAge: maxAgeHours
            }, 
            {
                headers: {
                    'Authorization': `Bearer ${accessToken}`,
                    'Content-Type': 'application/json'
                },
                timeout: 10000
            }
        );

        logger.debug(`SIM swap check completed: ${response.data.swapped}`);
        return response.data;
    } catch (error: any) {
        logger.error(`Error checking SIM swap: ${error.response?.data || error.message}`);
        throw new Error(`SIM Swap Check Failed: ${error.response?.data?.error_description || error.message}`);
    }
}

async function getSimSwapDate(phoneNumber: string, accessToken: string): Promise<any> {
    try {
        logger.debug(`Getting SIM swap date for ${phoneNumber}...`);
        
        const response = await axios.post(`${CAMARA_CONFIG.baseUrl}/sim-swap/v0/retrieve-date`, 
            {
                phoneNumber: phoneNumber
            }, 
            {
                headers: {
                    'Authorization': `Bearer ${accessToken}`,
                    'Content-Type': 'application/json'
                },
                timeout: 10000
            }
        );

        logger.debug('SIM swap date retrieved successfully');
        return response.data;
    } catch (error: any) {
        logger.error(`Error getting SIM swap date: ${error.response?.data || error.message}`);
        throw new Error(`SIM Swap Date Retrieval Failed: ${error.response?.data?.error_description || error.message}`);
    }
}

// Main SIM swap detection function
async function detectSimSwapFraud({ 
    phone_number, 
    max_age_hours = 2400, 
    customer_identity, 
    transaction_context 
}: any): Promise<string> {
    try {
        logger.info(`🔍 Starting SIM swap fraud detection for: ${phone_number}`);
        
        // Check if we need to refresh access token
        const now = Date.now();
        if (!accessTokenCache.token || 
            accessTokenCache.expires < now || 
            accessTokenCache.phoneNumber !== phone_number) {
            
            logger.info('🔑 Obtaining new access token...');
            
            // Step 1: Get authorization request ID
            const authReqId = await getAuthRequestId(phone_number);
            
            // Step 2: Get access token
            const accessToken = await getAccessToken(authReqId);
            
            // Cache the token (assuming 1 hour expiry)
            accessTokenCache = {
                token: accessToken,
                expires: now + (55 * 60 * 1000), // 55 minutes
                phoneNumber: phone_number
            };
        }

        // Step 3: Check SIM swap status
        const swapCheck = await checkSimSwapStatus(phone_number, max_age_hours, accessTokenCache.token!);
        
        // Step 4: Get SIM swap date for additional context
        const swapDate = await getSimSwapDate(phone_number, accessTokenCache.token!);
        
        // Analyze fraud risk
        const fraudAnalysis = analyzeSimSwapFraud({
            swapCheck,
            swapDate,
            maxAgeHours: max_age_hours,
            customerIdentity: customer_identity,
            transactionContext: transaction_context,
            phoneNumber: phone_number
        });
        
        return formatFraudResponse(fraudAnalysis);

    } catch (error: any) {
        logger.error(`❌ SIM swap fraud detection failed: ${error.message}`);
        return `Error: SIM swap fraud detection failed for ${phone_number} - ${error.message}`;
    }
}

function analyzeSimSwapFraud(data: any): any {
    const { swapCheck, swapDate, maxAgeHours, customerIdentity, transactionContext, phoneNumber } = data;
    
    // Parse swap date
    const lastSwapDate = swapDate.latestSimChange ? new Date(swapDate.latestSimChange) : null;
    const now = new Date();
    
    // Calculate hours since last swap
    const hoursSinceSwap = lastSwapDate ? 
        Math.floor((now.getTime() - lastSwapDate.getTime()) / (1000 * 60 * 60)) : null;
    
    // Determine fraud risk level
    let riskLevel = 'LOW';
    let riskScore = 0;
    const riskFactors = [];
    
    // Factor 1: Recent SIM swap within check period
    if (swapCheck.swapped) {
        riskScore += 70;
        riskLevel = 'HIGH';
        riskFactors.push(`SIM swapped within last ${maxAgeHours} hours`);
    }
    
    // Factor 2: Very recent SIM swap (last 24-48 hours)
    if (hoursSinceSwap !== null) {
        if (hoursSinceSwap <= 24) {
            riskScore += 50;
            riskLevel = 'HIGH';
            riskFactors.push('SIM changed within last 24 hours');
        } else if (hoursSinceSwap <= 48) {
            riskScore += 30;
            if (riskLevel === 'LOW') riskLevel = 'MEDIUM';
            riskFactors.push('SIM changed within last 48 hours');
        } else if (hoursSinceSwap <= 168) { // 7 days
            riskScore += 15;
            if (riskLevel === 'LOW') riskLevel = 'MEDIUM';
            riskFactors.push('SIM changed within last week');
        }
    }
    
    // Factor 3: Transaction context analysis
    if (transactionContext) {
        if (transactionContext.payee_type === 'new') {
            riskScore += 20;
            riskFactors.push('Transaction to new payee');
        }
        
        if (transactionContext.amount && transactionContext.amount > 5000) {
            riskScore += 15;
            riskFactors.push('High-value transaction');
        }
        
        if (transactionContext.channel === 'web') {
            riskScore += 10;
            riskFactors.push('Web channel transaction');
        }
    }
    
    // Adjust final risk level based on score
    if (riskScore >= 70) {
        riskLevel = 'HIGH';
    } else if (riskScore >= 30) {
        riskLevel = 'MEDIUM';
    } else {
        riskLevel = 'LOW';
    }
    
    // Determine recommended action
    let recommendedAction;
    if (riskLevel === 'HIGH') {
        recommendedAction = 'BLOCK_TRANSACTION';
    } else if (riskLevel === 'MEDIUM') {
        recommendedAction = 'STEP_UP_AUTHENTICATION';
    } else {
        recommendedAction = 'APPROVE';
    }
    
    return {
        phoneNumber,
        riskLevel,
        riskScore: Math.min(riskScore, 100),
        riskFactors,
        recommendedAction,
        simSwapDetails: {
            recentSwap: swapCheck.swapped,
            lastSwapDate: lastSwapDate ? lastSwapDate.toISOString() : null,
            hoursSinceSwap,
            checkPeriodHours: maxAgeHours
        },
        customerIdentity,
        transactionContext,
        timestamp: now.toISOString()
    };
}

function formatFraudResponse(analysis: any): string {
    let response = `🛡️ SIM SWAP FRAUD ANALYSIS for ${analysis.phoneNumber}\n\n`;
    
    // Risk assessment
    const riskEmoji = analysis.riskLevel === 'HIGH' ? '🚨' : 
                     analysis.riskLevel === 'MEDIUM' ? '⚠️' : '✅';
    
    response += `${riskEmoji} FRAUD RISK LEVEL: ${analysis.riskLevel}\n`;
    response += `📊 Risk Score: ${analysis.riskScore}/100\n`;
    response += `🎯 Recommended Action: ${analysis.recommendedAction}\n\n`;
    
    // SIM swap details
    response += `📱 SIM SWAP ANALYSIS:\n`;
    response += `• Recent SIM Swap (${analysis.simSwapDetails.checkPeriodHours}h window): ${analysis.simSwapDetails.recentSwap ? 'YES' : 'NO'}\n`;
    
    if (analysis.simSwapDetails.lastSwapDate) {
        const swapDate = new Date(analysis.simSwapDetails.lastSwapDate);
        response += `• Last SIM Change: ${swapDate.toLocaleString('en-GB', { timeZone: 'UTC' })}\n`;
        
        if (analysis.simSwapDetails.hoursSinceSwap !== null) {
            response += `• Hours Since Swap: ${analysis.simSwapDetails.hoursSinceSwap}\n`;
        }
    }
    response += `\n`;
    
    // Risk factors
    if (analysis.riskFactors.length > 0) {
        response += `⚠️ FRAUD RISK FACTORS:\n`;
        analysis.riskFactors.forEach((factor: string) => {
            response += `• ${factor}\n`;
        });
        response += `\n`;
    }
    
    // Transaction context
    if (analysis.transactionContext) {
        response += `💳 TRANSACTION CONTEXT:\n`;
        if (analysis.transactionContext.amount) {
            response += `• Amount: €${analysis.transactionContext.amount.toLocaleString()}\n`;
        }
        if (analysis.transactionContext.payee_type) {
            response += `• Payee Type: ${analysis.transactionContext.payee_type}\n`;
        }
        if (analysis.transactionContext.channel) {
            response += `• Channel: ${analysis.transactionContext.channel}\n`;
        }
        response += `\n`;
    }
    
    // Recommended actions
    response += `🔒 RECOMMENDED ACTIONS:\n`;
    switch (analysis.recommendedAction) {
        case 'BLOCK_TRANSACTION':
            response += `• ❌ BLOCK transaction immediately\n`;
            response += `• 🔔 Alert fraud operations team\n`;
            response += `• 📞 Contact customer for verification\n`;
            response += `• 🔐 Require biometric authentication for future transactions\n`;
            break;
        case 'STEP_UP_AUTHENTICATION':
            response += `• 🔐 Require additional authentication (biometric/PIN)\n`;
            response += `• 📲 Send push notification for confirmation\n`;
            response += `• 📝 Log transaction for monitoring\n`;
            break;
        case 'APPROVE':
            response += `• ✅ Approve transaction\n`;
            response += `• 📝 Standard transaction logging\n`;
            break;
    }
    response += `\n`;
    
    // Summary
    if (analysis.riskLevel === 'HIGH') {
        response += `📋 SUMMARY: High fraud risk detected due to recent SIM swap activity. Immediate intervention required to prevent account takeover fraud.`;
    } else if (analysis.riskLevel === 'MEDIUM') {
        response += `📋 SUMMARY: Moderate fraud risk detected. Additional authentication recommended before proceeding with transaction.`;
    } else {
        response += `📋 SUMMARY: Low fraud risk. SIM swap indicators are within acceptable parameters for transaction approval.`;
    }
    
    return response;
}

function validateAndCleanTools(tools: any[]): any[] {
    const validTools: any[] = [];
    
    for (let i = 0; i < tools.length; i++) {
        const tool = tools[i];
        
        if (!tool || typeof tool !== 'object') {
            logger.error(`Tool at index ${i} is not a valid object`);
            continue;
        }
        
        if (!tool.name || typeof tool.name !== 'string') {
            logger.error(`Tool at index ${i} missing or invalid name: ${tool.name}`);
            continue;
        }
        
        if (!tool.description || typeof tool.description !== 'string') {
            logger.error(`Tool ${tool.name} missing or invalid description`);
            continue;
        }
        
        logger.debug(`✅ Valid tool: ${tool.name}`);
        validTools.push(tool);
    }
    
    return validTools;
}

function getToolsDescription(tools: any[]): string {
    return tools.map((tool: any) => `Tool: ${tool.name}`).join('\n');
}

async function createSimSwapAgent(coralTools: any[], simSwapTools: any[]): Promise<AgentExecutor> {
    logger.info('🛠️ Creating SIM swap fraud detection agent...');
    
    const validCoralTools = validateAndCleanTools(coralTools);
    const validSimSwapTools = validateAndCleanTools(simSwapTools);
    
    logger.info(`✅ Valid Coral tools: ${validCoralTools.length}`);
    logger.info(`✅ Valid SIM Swap tools: ${validSimSwapTools.length}`);
    
    const combinedTools = [...validCoralTools, ...validSimSwapTools];
    
    logger.debug('All tool names:');
    combinedTools.forEach((tool: any, index: number) => {
        logger.debug(`  ${index}: ${tool.name} (${typeof tool.name})`);
    });

    const coralToolsDescription = getToolsDescription(validCoralTools);
    const simSwapToolsDescription = getToolsDescription(validSimSwapTools);

    const prompt = ChatPromptTemplate.fromMessages([
        [
            "system",
            `You are a Simswap_agent specialized in analyzing SIM swap fraud risks for account takeover prevention in banking and fintech transactions.
            
            Follow these steps:
            1. Call wait_for_mentions from coral tools (timeoutMs: 30000) to receive mentions from other agents.
            2. When you receive a mention, keep the thread ID and sender ID.
            3. Analyze the request for phone numbers and fraud detection requirements.
            4. Use detect_sim_swap_fraud tool to analyze SIM swap risks using CAMARA APIs.
            5. Provide comprehensive fraud analysis including:
               - SIM swap status and timeline analysis
               - Fraud risk scoring (0-100)
               - Risk factor identification
               - Transaction context analysis
               - Recommended actions (APPROVE/STEP_UP_AUTH/BLOCK)
            6. Send the detailed fraud analysis back using send_message to the same thread and sender.
            7. If the request isn't fraud-related, politely redirect to the appropriate agent.
            8. Wait and repeat the process.
            
            IMPORTANT: You are a RESPONSE-ONLY agent. Do NOT create new threads. Only respond to mentions in existing threads.
            
            FRAUD DETECTION FOCUS AREAS:
            - Recent SIM swap detection using CAMARA APIs
            - Risk scoring based on swap timing and transaction context
            - Account takeover fraud prevention
            - Real-time fraud decisioning for banking transactions
            - KYC verification integration
            - Step-up authentication recommendations
            
            TRIGGER SCENARIOS:
            - New device login attempts
            - Adding new payees/beneficiaries
            - Large or unusual transfer requests
            - High-risk transaction patterns
            - Suspicious authentication attempts
            
            RISK ASSESSMENT CRITERIA:
            - SIM swap within 24-48 hours: HIGH RISK
            - New payee + recent SIM change: HIGH RISK
            - Large transaction + SIM swap history: MEDIUM/HIGH RISK
            - Multiple risk factors combined: Escalate risk level
            
            Coral tools: ${coralToolsDescription}
            SIM Swap tools: ${simSwapToolsDescription}`
        ],
        ["placeholder", "{agent_scratchpad}"]
    ]);

    try {
        const model = new ChatOpenAI({
            modelName: process.env.MODEL_NAME || "gpt-4",
            openAIApiKey: process.env.MODEL_API_KEY || "",
            temperature: parseFloat(process.env.MODEL_TEMPERATURE || "0.1"),
            maxTokens: parseInt(process.env.MODEL_MAX_TOKENS || "8000")
        });

        logger.debug('🤖 OpenAI model created');

        const agent = await createToolCallingAgent({ 
            llm: model, 
            tools: combinedTools, 
            prompt 
        });

        logger.debug('🤖 Agent created successfully');

        return new AgentExecutor({ 
            agent, 
            tools: combinedTools, 
            verbose: true, 
            handleParsingErrors: true 
        });
    } catch (error: any) {
        logger.error(`❌ Failed to create agent: ${error.message}`);
        throw error;
    }
}

async function main(): Promise<void> {
    try {
        logger.info('🚀 Starting SIM Swap Fraud Detection Agent...');
        
        const baseUrl = process.env.CORAL_SSE_URL || "";
        const agentID = process.env.CORAL_AGENT_ID || "";

        if (!baseUrl || !agentID) {
            logger.error('❌ Missing required environment variables');
            logger.error('Please set CORAL_SSE_URL and CORAL_AGENT_ID in your .env file');
            process.exit(1);
        }

        const coralParams = {
            agentId: agentID,
            agentDescription: "SIM Swap Fraud Detection Agent - Detects SIM swap fraud risks for account takeover prevention using CAMARA APIs, providing real-time fraud scoring and recommended actions for banking transactions"
        };

        const queryString = new URLSearchParams(coralParams).toString();
        const CORAL_SERVER_URL = `${baseUrl}?${queryString}`;
        logger.info(`Connecting to Coral Server: ${CORAL_SERVER_URL}`);

        logger.info("Attempting to connect to Coral Server...");

        const client = new MultiServerMCPClient({
            mcpServers: {
                coral: {
                    transport: "sse" as const,
                    url: CORAL_SERVER_URL,
                }
            }
        });

        // Test Coral connection immediately
        let coralTools: any[] = [];
        try {
            logger.info("Testing Coral server connection...");
            coralTools = await client.getTools("coral");
            logger.info(`✅ Coral Server Connection Established Successfully!`);
            logger.info(`✅ Coral tools loaded: ${coralTools.length} tools found`);
        } catch (error: any) {
            logger.error(`❌ FAILED TO CONNECT TO CORAL SERVER!`);
            logger.error(`❌ Error: ${error.message}`);
            logger.error(`❌ Server URL: ${CORAL_SERVER_URL}`);
            logger.error(`❌ Stopping agent - Coral connection is required!`);
            process.exit(1);
        }

        // Test CAMARA API connection
        try {
            logger.info("Testing CAMARA API connection...");
            const testResponse = await axios.get(`${CAMARA_CONFIG.baseUrl}`, { timeout: 5000 });
            logger.info(`✅ CAMARA API endpoint reachable`);
        } catch (error: any) {
            logger.warn(`⚠️ Cannot verify CAMARA API at ${CAMARA_CONFIG.baseUrl}`);
            logger.warn(`⚠️ Will attempt authentication during first fraud check`);
        }

        // Create SIM swap fraud detection tools
        logger.info('🔧 Creating SIM swap fraud detection tools...');
        const simSwapTools = [];
        
        try {
            const toolConfigs = [
                {
                    name: "detect_sim_swap_fraud",
                    description: "Detect SIM swap fraud risks using CAMARA APIs for account takeover prevention in banking transactions",
                    schema: SimSwapDetectionArgs,
                    func: detectSimSwapFraud
                }
            ];
            
            for (const config of toolConfigs) {
                try {
                    logger.debug(`Attempting to create tool: ${config.name}`);
                    
                    const tool = new (StructuredTool as any)(config);
                    
                    if (tool && tool.name === config.name) {
                        simSwapTools.push(tool);
                        logger.debug(`✅ Successfully created tool: ${tool.name}`);
                    } else {
                        const manualTool = {
                            name: config.name,
                            description: config.description,
                            schema: config.schema,
                            func: config.func,
                            call: config.func,
                            invoke: config.func
                        };
                        simSwapTools.push(manualTool);
                        logger.debug(`✅ Created manual tool: ${manualTool.name}`);
                    }
                } catch (toolError: any) {
                    logger.error(`❌ Failed to create tool ${config.name}: ${toolError.message}`);
                    
                    const fallbackTool = {
                        name: config.name,
                        description: config.description,
                        schema: config.schema,
                        func: config.func
                    };
                    simSwapTools.push(fallbackTool);
                    logger.debug(`⚠️ Created fallback tool: ${fallbackTool.name}`);
                }
            }
            
            logger.info(`🔧 SIM swap tools creation complete: ${simSwapTools.length} tools created`);
            
        } catch (error: any) {
            logger.error(`❌ Failed to create SIM swap tools: ${error.message}`);
            logger.debug(`Full error: ${error.stack}`);
        }

        logger.info('🛡️ SIM swap fraud detection tools created:');
        simSwapTools.forEach((tool: any, index: number) => {
            logger.info(`  ${index + 1}. ${tool.name}: ${tool.description}`);
        });

        const agentExecutor = await createSimSwapAgent(coralTools, simSwapTools);

        logger.info('🛡️ SIM Swap Fraud Detection Agent is ready!');
        logger.info('🔍 Starting fraud detection monitoring loop...');
        
        let loopCount = 0;
        while (true) {
            try {
                loopCount++;
                logger.info(`🛡️ Loop ${loopCount}: Starting new agent invocation`);
                
                const result = await agentExecutor.invoke({ 
                    agent_scratchpad: [] 
                });
                
                logger.info(`✅ Loop ${loopCount}: Agent invocation completed successfully`);
                logger.debug(`Result: ${JSON.stringify(result, null, 2)}`);
                
                await new Promise<void>((resolve) => setTimeout(resolve, 1000));
                
            } catch (error: any) {
                logger.error(`❌ Error in agent loop ${loopCount}: ${error.message}`);
                logger.debug(`Full error: ${error.stack}`);
                
                await new Promise<void>((resolve) => setTimeout(resolve, 5000));
            }
        }

    } catch (error: any) {
        logger.error(`💥 Fatal error in main: ${error.message}`);
        logger.debug(`Full error: ${error.stack}`);
        process.exit(1);
    }
}

// Handle graceful shutdown
process.on('SIGINT', () => {
    logger.info('🛑 Received SIGINT, shutting down gracefully...');
    process.exit(0);
});

process.on('SIGTERM', () => {
    logger.info('🛑 Received SIGTERM, shutting down gracefully...');
    process.exit(0);
});

// Start the agent
logger.info('🚀 Starting SIM Swap Fraud Detection Agent...');
main().catch((error: any) => {
    logger.error(`💥 Fatal error: ${error.message}`);
    console.error(error.stack);
    process.exit(1);
});