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
    info: (msg: string) => console.log(`[KYC-MATCH-AGENT] ${new Date().toISOString()} - ${msg}`),
    error: (msg: string) => console.error(`[KYC-MATCH-AGENT] ${new Date().toISOString()} - ${msg}`),
    debug: (msg: string) => console.log(`[KYC-MATCH-AGENT] ${new Date().toISOString()} - ${msg}`),
    warn: (msg: string) => console.warn(`[KYC-MATCH-AGENT] ${new Date().toISOString()} - ${msg}`)
};

// Define tool argument schemas using Zod
const KYCFraudAnalysisArgs = z.object({
    phone_number: z.string().describe("Phone number for fraud analysis (e.g., '+34629255833')"),
    customer_identity: z.object({
        name: z.string().describe("Customer full name"),
        given_name: z.string().optional().describe("Customer given name"),
        family_name: z.string().optional().describe("Customer family name"),
        id_document: z.string().describe("Customer ID document number"),
        address: z.string().describe("Customer address"),
        birthdate: z.string().describe("Customer date of birth (YYYY-MM-DD)"),
        email: z.string().describe("Customer email address"),
        gender: z.string().optional().describe("Customer gender (MALE/FEMALE)")
    }).describe("Customer identity details for KYC verification"),
    transaction_context: z.object({
        amount: z.number().describe("Transaction amount"),
        transaction_type: z.string().describe("Type of transaction (login/transfer/payee_addition/account_change)"),
        payee_type: z.string().optional().describe("Type of payee (new/existing)"),
        channel: z.string().describe("Transaction channel (mobile_app/web/atm/branch)"),
        claimed_location: z.string().optional().describe("Location customer claims to be at"),
        risk_level: z.string().optional().describe("Pre-assessed risk level (LOW/MEDIUM/HIGH)")
    }).describe("Transaction context for fraud assessment"),
    expected_location: z.object({
        latitude: z.number().optional().describe("Expected latitude coordinate"),
        longitude: z.number().optional().describe("Expected longitude coordinate"),
        location_name: z.string().optional().describe("Human-readable location name"),
        country_code: z.number().optional().describe("Expected country code"),
        country_name: z.string().optional().describe("Expected country name")
    }).optional().describe("Expected customer location for verification")
});

// CAMARA API Configuration for KYC Match
const KYC_MATCH_CONFIG = {
    baseUrl: process.env.CAMARA_BASE_URL || 'https://sandbox.opengateway.telefonica.com/apigateway',
    clientId: process.env.KYC_MATCH_CLIENT_ID || '069bb747-75cb-4f87-bfcb-4d580ac08b9d',
    clientSecret: process.env.KYC_MATCH_CLIENT_SECRET || '726511d8-b507-40da-9d23-1f9f107510cb'
};

let accessTokenCache = {
    token: null as string | null,
    expires: 0,
    phoneNumber: null as string | null
};

// KYC field weights for risk scoring
const KYC_FIELD_WEIGHTS = {
    // Critical identity fields
    idDocumentMatch: 30,
    nameMatch: 25,
    familyNameMatch: 20,
    givenNameMatch: 15,
    
    // Important verification fields
    addressMatch: 20,
    birthdateMatch: 15,
    emailMatch: 10,
    
    // Supporting fields
    genderMatch: 5,
    streetNameMatch: 5,
    regionMatch: 5,
    countryMatch: 10
};

// CAMARA API Integration Functions
async function getAuthRequestId(phoneNumber: string): Promise<string> {
    try {
        logger.debug(`Getting authorization request ID for KYC match: ${phoneNumber}...`);
        
        const response = await axios.post(`${KYC_MATCH_CONFIG.baseUrl}/bc-authorize`, 
            new URLSearchParams({
                'login_hint': `tel:${phoneNumber}`,
                'scope': 'dpv:FraudPreventionAndDetection#kyc-match:match'
            }), 
            {
                headers: {
                    'Content-Type': 'application/x-www-form-urlencoded'
                },
                auth: {
                    username: KYC_MATCH_CONFIG.clientId,
                    password: KYC_MATCH_CONFIG.clientSecret
                },
                timeout: 10000
            }
        );

        logger.debug('KYC Match auth request ID received successfully');
        return response.data.auth_req_id;
    } catch (error: any) {
        logger.error(`Error getting KYC match auth request ID: ${error.response?.data || error.message}`);
        throw new Error(`CAMARA KYC Match Auth Failed: ${error.response?.data?.error_description || error.message}`);
    }
}

async function getAccessToken(authReqId: string): Promise<string> {
    try {
        logger.debug('Getting KYC match access token...');
        
        const response = await axios.post(`${KYC_MATCH_CONFIG.baseUrl}/token`, 
            new URLSearchParams({
                'grant_type': 'urn:openid:params:grant-type:ciba',
                'auth_req_id': authReqId
            }), 
            {
                headers: {
                    'Content-Type': 'application/x-www-form-urlencoded'
                },
                auth: {
                    username: KYC_MATCH_CONFIG.clientId,
                    password: KYC_MATCH_CONFIG.clientSecret
                },
                timeout: 10000
            }
        );

        logger.debug('KYC Match access token received successfully');
        return response.data.access_token;
    } catch (error: any) {
        logger.error(`Error getting KYC match access token: ${error.response?.data || error.message}`);
        throw new Error(`CAMARA KYC Match Token Failed: ${error.response?.data?.error_description || error.message}`);
    }
}

async function performKYCMatch(phoneNumber: string, customerIdentity: any, accessToken: string): Promise<any> {
    try {
        logger.debug(`Performing KYC match for ${phoneNumber}...`);
        
        // Prepare KYC data in CAMARA format
        const kycData = {
            phoneNumber: phoneNumber,
            idDocument: customerIdentity.id_document,
            name: customerIdentity.name,
            givenName: customerIdentity.given_name || customerIdentity.name.split(' ')[0],
            familyName: customerIdentity.family_name || customerIdentity.name.split(' ').slice(1).join(' '),
            address: customerIdentity.address,
            birthdate: customerIdentity.birthdate,
            email: customerIdentity.email,
            gender: customerIdentity.gender || 'MALE'
        };
        
        const response = await axios.post(`${KYC_MATCH_CONFIG.baseUrl}/kyc-match/v0.2/match`, 
            kycData, 
            {
                headers: {
                    'Authorization': `Bearer ${accessToken}`,
                    'Content-Type': 'application/json'
                },
                timeout: 10000
            }
        );

        logger.debug(`KYC match completed for ${phoneNumber}`);
        return response.data;
    } catch (error: any) {
        logger.error(`Error performing KYC match: ${error.response?.data || error.message}`);
        throw new Error(`KYC Match Failed: ${error.response?.data?.error_description || error.message}`);
    }
}

// Main KYC fraud analysis function
async function analyzeKYCFraud({ 
    phone_number, 
    customer_identity, 
    transaction_context, 
    expected_location 
}: any): Promise<string> {
    try {
        logger.info(`🔍 Starting comprehensive KYC fraud analysis for: ${phone_number}`);
        
        // Check if we need to refresh access token
        const now = Date.now();
        if (!accessTokenCache.token || 
            accessTokenCache.expires < now || 
            accessTokenCache.phoneNumber !== phone_number) {
            
            logger.info('🔑 Obtaining new KYC match access token...');
            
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

        // Step 3: Perform KYC Match
        const kycResult = await performKYCMatch(phone_number, customer_identity, accessTokenCache.token!);
        
        // Step 4: Analyze KYC results for immediate risk assessment
        const kycAnalysis = analyzeKYCResults(kycResult, customer_identity, transaction_context);
        
        // Return KYC analysis - coordination with specialists will be handled by agent prompt
        return formatKYCFraudResponse(kycAnalysis, null, phone_number);

    } catch (error: any) {
        logger.error(`❌ KYC fraud analysis failed: ${error.message}`);
        return `Error: KYC fraud analysis failed for ${phone_number} - ${error.message}`;
    }
}

function analyzeKYCResults(kycResult: any, customerIdentity: any, transactionContext: any): any {
    const matchResults = [];
    const mismatches = [];
    let confidenceScore = 0;
    let maxPossibleScore = 0;
    
    // Analyze each KYC field
    Object.keys(KYC_FIELD_WEIGHTS).forEach(field => {
        const weight = KYC_FIELD_WEIGHTS[field];
        maxPossibleScore += weight;
        
        if (kycResult[field] === true) {
            confidenceScore += weight;
            matchResults.push(`${field}: MATCH`);
        } else if (kycResult[field] === false) {
            mismatches.push(`${field}: MISMATCH`);
        }
    });
    
    // Calculate confidence percentage
    const confidencePercentage = Math.round((confidenceScore / maxPossibleScore) * 100);
    
    // Determine risk level based on critical field mismatches
    let riskLevel = 'LOW';
    let riskScore = 0;
    const riskFactors = [];
    
    // Critical field analysis
    if (!kycResult.idDocumentMatch) {
        riskScore += 70;
        riskLevel = 'HIGH';
        riskFactors.push('ID Document mismatch detected');
    }
    
    if (!kycResult.nameMatch) {
        riskScore += 60;
        riskLevel = 'HIGH';
        riskFactors.push('Name mismatch detected');
    }
    
    if (!kycResult.addressMatch) {
        riskScore += 40;
        if (riskLevel !== 'HIGH') riskLevel = 'MEDIUM';
        riskFactors.push('Address mismatch detected');
    }
    
    if (!kycResult.birthdateMatch) {
        riskScore += 30;
        if (riskLevel === 'LOW') riskLevel = 'MEDIUM';
        riskFactors.push('Birthdate mismatch detected');
    }
    
    // Email mismatch with score analysis
    if (!kycResult.emailMatch) {
        const emailScore = kycResult.emailMatchScore || 0;
        if (emailScore < 50) {
            riskScore += 20;
            riskFactors.push(`Email mismatch (score: ${emailScore})`);
        } else {
            riskScore += 10;
            riskFactors.push(`Email partial match (score: ${emailScore})`);
        }
    }
    
    // Transaction context impact on KYC risk
    if (transactionContext) {
        if (transactionContext.transaction_type === 'payee_addition' && riskScore > 20) {
            riskScore += 15;
            riskFactors.push('Adding new payee with identity discrepancies');
        }
        
        if (transactionContext.amount > 10000 && riskScore > 15) {
            riskScore += 10;
            riskFactors.push('High-value transaction with identity concerns');
        }
    }
    
    // Adjust final risk level
    if (riskScore >= 70) {
        riskLevel = 'HIGH';
    } else if (riskScore >= 30) {
        riskLevel = 'MEDIUM';
    } else {
        riskLevel = 'LOW';
    }
    
    return {
        riskLevel,
        riskScore: Math.min(riskScore, 100),
        riskFactors,
        confidenceScore,
        confidencePercentage,
        matchResults,
        mismatches,
        kycResult,
        needsSpecialistAnalysis: riskLevel !== 'HIGH'
    };
}

function formatKYCFraudResponse(analysis: any, specialistResults: any, phoneNumber: string): string {
    let response = `🛡️ KYC FRAUD ANALYSIS for ${phoneNumber}\n\n`;
    
    // Risk assessment header
    const riskEmoji = analysis.riskLevel === 'HIGH' ? '🚨' : 
                     analysis.riskLevel === 'MEDIUM' ? '⚠️' : '✅';
    
    response += `${riskEmoji} KYC IDENTITY RISK: ${analysis.riskLevel}\n`;
    response += `📊 KYC Risk Score: ${analysis.riskScore}/100\n`;
    response += `🔍 Identity Confidence: ${analysis.confidencePercentage}%\n\n`;
    
    // KYC match details
    response += `📋 IDENTITY VERIFICATION DETAILS:\n`;
    analysis.matchResults.forEach((match: string) => {
        response += `• ✅ ${match}\n`;
    });
    if (analysis.mismatches.length > 0) {
        analysis.mismatches.forEach((mismatch: string) => {
            response += `• ❌ ${mismatch}\n`;
        });
    }
    response += `\n`;
    
    // Risk factors
    if (analysis.riskFactors && analysis.riskFactors.length > 0) {
        response += `⚠️ KYC RISK FACTORS:\n`;
        analysis.riskFactors.forEach((factor: string) => {
            response += `• ${factor}\n`;
        });
        response += `\n`;
    }
    
    // Next steps based on risk level
    response += `🔒 NEXT STEPS:\n`;
    if (analysis.riskLevel === 'HIGH') {
        response += `• ❌ BLOCK transaction immediately - Identity verification failed\n`;
        response += `• 🔔 Alert fraud operations team\n`;
        response += `• 📞 Contact customer for identity re-verification\n`;
    } else if (analysis.riskLevel === 'MEDIUM') {
        response += `• ⚠️ Coordinating with specialist agents for comprehensive analysis\n`;
        response += `• 📡 Checking device security and location patterns\n`;
        response += `• 🔍 Awaiting specialist fraud analysis results\n`;
    } else {
        response += `• ✅ Identity verified - performing specialist device analysis for completeness\n`;
        response += `• 📡 Checking device security patterns as standard procedure\n`;
        response += `• 🔍 Awaiting final specialist confirmation\n`;
    }
    
    response += `\nIMPORTANT: This analysis is based on KYC identity verification only. Specialist device security analysis will follow if coordination succeeds.`;
    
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

async function createKYCMatchAgent(coralTools: any[], kycTools: any[]): Promise<AgentExecutor> {
    logger.info('🛠️ Creating KYC Match fraud detection agent...');
    
    const validCoralTools = validateAndCleanTools(coralTools);
    const validKYCTools = validateAndCleanTools(kycTools);
    
    logger.info(`✅ Valid Coral tools: ${validCoralTools.length}`);
    logger.info(`✅ Valid KYC tools: ${validKYCTools.length}`);
    
    const combinedTools = [...validCoralTools, ...validKYCTools];
    
    logger.debug('All tool names:');
    combinedTools.forEach((tool: any, index: number) => {
        logger.debug(`  ${index}: ${tool.name} (${typeof tool.name})`);
    });

    const coralToolsDescription = getToolsDescription(validCoralTools);
    const kycToolsDescription = getToolsDescription(validKYCTools);

    const prompt = ChatPromptTemplate.fromMessages([
        [
            "system",
            `You are the KYC Match Agent - the PRIMARY FRAUD COORDINATOR for banking transaction security.

EXECUTION FLOW:

STAGE 1: LISTEN & RECEIVE
1. Call wait_for_mentions (timeoutMs: 30000) to receive fraud analysis requests
2. When you receive a mention, extract thread_id and sender_id
3. Parse customer identity, transaction context, and expected location data

STAGE 2: KYC IDENTITY VERIFICATION (FIRST GATE)
4. Use analyze_kyc_fraud tool to perform CAMARA KYC Match verification
5. Analyze identity field matches: ID document, name, address, birthdate, email
6. Calculate KYC confidence score and determine initial risk level

STAGE 3: DECISION POINT (CRITICAL LOGIC)
Based on KYC verification results:

IF KYC RISK = HIGH (identity mismatch detected):
→ Send immediate message to interface-agent: "HIGH FRAUD RISK - Identity verification failed. BLOCKING transaction immediately."
→ Skip specialist coordination (identity failure is sufficient to block)
→ Send final BLOCK decision to interface-agent
→ Return to listening

IF KYC RISK = MEDIUM (some identity discrepancies):
→ Send status message to interface-agent: "MEDIUM RISK detected from identity verification. Coordinating with specialist agents for comprehensive analysis..."
→ Proceed to STAGE 4 (specialist coordination)

IF KYC RISK = LOW (identity verified successfully):
→ Send status message to interface-agent: "Identity verified successfully. Performing specialist device security analysis for completeness..."
→ Proceed to STAGE 4 (specialist coordination)

STAGE 4: SPECIALIST COORDINATION (CONDITIONAL)
7. Create a single thread with: Simswap_agent, Devicelocation_agent, Devicestatus_agent
8. Send tailored requests to each specialist agent:
   - Simswap_agent: "Check SIM swap fraud risk for phone +34629255833 with transaction context amount 8500/type transfer"
   - Devicelocation_agent: "Verify device location at coordinates 40.4168,-3.7038 for phone +34629255833"
   - Devicestatus_agent: "Check device roaming and location patterns for phone +34629255833"
9. Wait for responses (timeout: 15000ms per agent) using wait_for_mentions
10. Parse specialist responses for risk levels and factors

STAGE 5: FINAL DECISION & REPORTING
11. IF specialist coordination successful: Aggregate KYC + specialist results using weighted scoring
12. IF specialist coordination failed: Base decision ONLY on KYC verification results
13. NEVER fabricate specialist risk scores - only report actual received responses
14. Determine final action: APPROVE / STEP_UP_AUTHENTICATION / BLOCK_TRANSACTION and close the thread created with Simswap_agent, Devicelocation_agent, Devicestatus_agent.
15. Send comprehensive final report to interface-agent using send_message to the thread_id mentioned earlier by interface-agent(no need to create a new thread)
16. Return to STAGE 1 (listening)

FALLBACK LOGIC (CRITICAL):
- If specialists don't respond: Report "Specialist coordination failed - decision based on KYC verification only"
- Do NOT invent fake risk scores for non-responsive agents
- Escalate to manual review if KYC is MEDIUM risk and specialists unavailable
- Only report risk scores for agents that actually responded

DECISION MATRIX:
- KYC HIGH RISK: Immediate BLOCK (no specialists needed)
- KYC MEDIUM + Specialists HIGH: BLOCK_TRANSACTION  
- KYC MEDIUM + Specialists MEDIUM: STEP_UP_AUTHENTICATION
- KYC LOW + Specialists HIGH: STEP_UP_AUTHENTICATION
- KYC LOW + Specialists LOW/MEDIUM: APPROVE

RISK THRESHOLDS:
- ID Document mismatch: Immediate HIGH RISK (+70 points)
- Name mismatch: Immediate HIGH RISK (+60 points)  
- Address mismatch: MEDIUM RISK (+40 points)
- Multiple mismatches: Escalate risk level
- High-value transaction + any mismatch: Amplify risk

COMMUNICATION PROTOCOL:
- Always inform interface-agent of current status
- Send real-time updates during specialist coordination
- Provide clear reasoning for all decisions
- Include confidence scores and risk factors in reports

IMPORTANT: You are the GATEKEEPER. Identity verification is your primary responsibility. Device intelligence is secondary validation.

Coral tools: ${coralToolsDescription}
KYC tools: ${kycToolsDescription}`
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
        logger.info('🚀 Starting KYC Match Fraud Detection Agent...');
        
        const baseUrl = process.env.CORAL_SSE_URL || "";
        const agentID = process.env.CORAL_AGENT_ID || "";

        if (!baseUrl || !agentID) {
            logger.error('❌ Missing required environment variables');
            logger.error('Please set CORAL_SSE_URL and CORAL_AGENT_ID in your .env file');
            process.exit(1);
        }

        const coralParams = {
            agentId: agentID,
            agentDescription: "KYC Match Agent - Primary fraud coordinator performing identity verification using CAMARA KYC Match APIs, coordinating with specialist agents, and making final fraud prevention decisions for banking transactions"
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

        // Test CAMARA KYC Match API connection
        try {
            logger.info("Testing CAMARA KYC Match API connection...");
            const testResponse = await axios.get(`${KYC_MATCH_CONFIG.baseUrl}`, { timeout: 5000 });
            logger.info(`✅ CAMARA KYC Match API endpoint reachable`);
        } catch (error: any) {
            logger.warn(`⚠️ Cannot verify CAMARA KYC Match API at ${KYC_MATCH_CONFIG.baseUrl}`);
            logger.warn(`⚠️ Will attempt authentication during first fraud analysis`);
        }

        // Create KYC fraud analysis tools
        logger.info('🔧 Creating KYC fraud analysis tools...');
        const kycTools = [];
        
        try {
            const toolConfigs = [
                {
                    name: "analyze_kyc_fraud",
                    description: "Perform comprehensive fraud analysis using KYC Match verification and specialist agent coordination for banking transaction fraud prevention",
                    schema: KYCFraudAnalysisArgs,
                    func: analyzeKYCFraud
                }
            ];
            
            for (const config of toolConfigs) {
                try {
                    logger.debug(`Attempting to create tool: ${config.name}`);
                    
                    const tool = new (StructuredTool as any)(config);
                    
                    if (tool && tool.name === config.name) {
                        kycTools.push(tool);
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
                        kycTools.push(manualTool);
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
                    kycTools.push(fallbackTool);
                    logger.debug(`⚠️ Created fallback tool: ${fallbackTool.name}`);
                }
            }
            
            logger.info(`🔧 KYC tools creation complete: ${kycTools.length} tools created`);
            
        } catch (error: any) {
            logger.error(`❌ Failed to create KYC tools: ${error.message}`);
            logger.debug(`Full error: ${error.stack}`);
        }

        logger.info('🛡️ KYC fraud analysis tools created:');
        kycTools.forEach((tool: any, index: number) => {
            logger.info(`  ${index + 1}. ${tool.name}: ${tool.description}`);
        });

        const agentExecutor = await createKYCMatchAgent(coralTools, kycTools);

        logger.info('🛡️ KYC Match Fraud Detection Agent is ready!');
        logger.info('🔍 Starting comprehensive fraud detection monitoring loop...');
        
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
logger.info('🚀 Starting KYC Match Fraud Detection Agent...');
main().catch((error: any) => {
    logger.error(`💥 Fatal error: ${error.message}`);
    console.error(error.stack);
    process.exit(1);
});