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
    info: (msg: string) => console.log(`[DEVICE-STATUS-AGENT] ${new Date().toISOString()} - ${msg}`),
    error: (msg: string) => console.error(`[DEVICE-STATUS-AGENT] ${new Date().toISOString()} - ${msg}`),
    debug: (msg: string) => console.log(`[DEVICE-STATUS-AGENT] ${new Date().toISOString()} - ${msg}`),
    warn: (msg: string) => console.warn(`[DEVICE-STATUS-AGENT] ${new Date().toISOString()} - ${msg}`)
};

// Define tool argument schemas using Zod
const DeviceStatusDetectionArgs = z.object({
    phone_number: z.string().describe("Phone number to check device status (e.g., '+34629255833')"),
    expected_location: z.object({
        country_code: z.number().optional().describe("Expected country code for the customer (e.g., 34 for Spain)"),
        country_name: z.string().optional().describe("Expected country name (e.g., 'Spain')"),
        region: z.string().optional().describe("Expected region or city")
    }).optional().describe("Customer's expected location based on profile"),
    customer_identity: z.object({
        name: z.string().optional().describe("Customer full name"),
        address: z.string().optional().describe("Customer registered address"),
        travel_patterns: z.array(z.string()).optional().describe("Known travel patterns or frequent countries")
    }).optional().describe("Customer identity and travel profile"),
    transaction_context: z.object({
        amount: z.number().optional().describe("Transaction amount"),
        transaction_type: z.string().optional().describe("Type of transaction (transfer/login/payee_addition)"),
        channel: z.string().optional().describe("Transaction channel (mobile_app/web/atm)"),
        timestamp: z.string().optional().describe("Transaction timestamp")
    }).optional().describe("Transaction context for location fraud assessment")
});

// CAMARA API Configuration for Device Status
const DEVICE_STATUS_CONFIG = {
    baseUrl: process.env.CAMARA_BASE_URL || 'https://sandbox.opengateway.telefonica.com/apigateway',
    clientId: process.env.DEVICE_STATUS_CLIENT_ID || 'aecf81fc-14e5-4e91-bf0b-ffd82b611161',
    clientSecret: process.env.DEVICE_STATUS_CLIENT_SECRET || 'aeaad24d-362a-453c-a6a0-dd1fabfa146f'
};

let accessTokenCache = {
    token: null as string | null,
    expires: 0,
    phoneNumber: null as string | null
};

// Country code mapping for better fraud analysis
const COUNTRY_CODES = {
    34: 'Spain',
    33: 'France',
    49: 'Germany',
    44: 'United Kingdom',
    39: 'Italy',
    1: 'United States',
    234: 'Nigeria', // Common in fraud scenarios
    86: 'China',
    91: 'India',
    55: 'Brazil'
};

// CAMARA API Integration Functions
async function getAuthRequestId(phoneNumber: string): Promise<string> {
    try {
        logger.debug(`Getting authorization request ID for device status check: ${phoneNumber}...`);
        
        const response = await axios.post(`${DEVICE_STATUS_CONFIG.baseUrl}/bc-authorize`, 
            new URLSearchParams({
                'login_hint': `tel:${phoneNumber}`,
                'scope': 'dpv:FraudPreventionAndDetection#device-status-roaming-read'
            }), 
            {
                headers: {
                    'Content-Type': 'application/x-www-form-urlencoded'
                },
                auth: {
                    username: DEVICE_STATUS_CONFIG.clientId,
                    password: DEVICE_STATUS_CONFIG.clientSecret
                },
                timeout: 10000
            }
        );

        logger.debug('Device Status auth request ID received successfully');
        return response.data.auth_req_id;
    } catch (error: any) {
        logger.error(`Error getting device status auth request ID: ${error.response?.data || error.message}`);
        throw new Error(`CAMARA Device Status Auth Failed: ${error.response?.data?.error_description || error.message}`);
    }
}

async function getAccessToken(authReqId: string): Promise<string> {
    try {
        logger.debug('Getting device status access token...');
        
        const response = await axios.post(`${DEVICE_STATUS_CONFIG.baseUrl}/token`, 
            new URLSearchParams({
                'grant_type': 'urn:openid:params:grant-type:ciba',
                'auth_req_id': authReqId
            }), 
            {
                headers: {
                    'Content-Type': 'application/x-www-form-urlencoded'
                },
                auth: {
                    username: DEVICE_STATUS_CONFIG.clientId,
                    password: DEVICE_STATUS_CONFIG.clientSecret
                },
                timeout: 10000
            }
        );

        logger.debug('Device Status access token received successfully');
        return response.data.access_token;
    } catch (error: any) {
        logger.error(`Error getting device status access token: ${error.response?.data || error.message}`);
        throw new Error(`CAMARA Device Status Token Failed: ${error.response?.data?.error_description || error.message}`);
    }
}

async function checkDeviceRoamingStatus(phoneNumber: string, accessToken: string): Promise<any> {
    try {
        logger.debug(`Checking device roaming status for ${phoneNumber}...`);
        
        const response = await axios.post(`${DEVICE_STATUS_CONFIG.baseUrl}/device-status/v0/roaming`, 
            {
                ueId: {
                    msisdn: phoneNumber
                }
            }, 
            {
                headers: {
                    'Authorization': `Bearer ${accessToken}`,
                    'Content-Type': 'application/json'
                },
                timeout: 10000
            }
        );

        logger.debug(`Device roaming status retrieved: ${JSON.stringify(response.data)}`);
        return response.data;
    } catch (error: any) {
        logger.error(`Error checking device roaming status: ${error.response?.data || error.message}`);
        throw new Error(`Device Status Check Failed: ${error.response?.data?.error_description || error.message}`);
    }
}

// Main device status fraud detection function
async function detectLocationFraud({ 
    phone_number, 
    expected_location, 
    customer_identity, 
    transaction_context 
}: any): Promise<string> {
    try {
        logger.info(`🌍 Starting location-based fraud detection for: ${phone_number}`);
        
        // Check if we need to refresh access token
        const now = Date.now();
        if (!accessTokenCache.token || 
            accessTokenCache.expires < now || 
            accessTokenCache.phoneNumber !== phone_number) {
            
            logger.info('🔑 Obtaining new device status access token...');
            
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

        // Step 3: Check device roaming status
        const deviceStatus = await checkDeviceRoamingStatus(phone_number, accessTokenCache.token!);
        
        // Analyze location fraud risk
        const fraudAnalysis = analyzeLocationFraud({
            deviceStatus,
            expectedLocation: expected_location,
            customerIdentity: customer_identity,
            transactionContext: transaction_context,
            phoneNumber: phone_number
        });
        
        return formatLocationFraudResponse(fraudAnalysis);

    } catch (error: any) {
        logger.error(`❌ Location fraud detection failed: ${error.message}`);
        return `Error: Location fraud detection failed for ${phone_number} - ${error.message}`;
    }
}

function analyzeLocationFraud(data: any): any {
    const { deviceStatus, expectedLocation, customerIdentity, transactionContext, phoneNumber } = data;
    
    // Extract device location information
    const isRoaming = deviceStatus.roaming || false;
    const currentCountryCode = deviceStatus.countryCode;
    const currentCountryName = COUNTRY_CODES[currentCountryCode] || `Country ${currentCountryCode}`;
    
    // Determine expected country
    const expectedCountryCode = expectedLocation?.country_code || 34; // Default to Spain
    const expectedCountryName = expectedLocation?.country_name || COUNTRY_CODES[expectedCountryCode] || 'Spain';
    
    // Calculate fraud risk level
    let riskLevel = 'LOW';
    let riskScore = 0;
    const riskFactors = [];
    const locationAlerts = [];
    
    // Factor 1: Unexpected roaming
    if (isRoaming) {
        riskScore += 40;
        riskFactors.push('Device is currently roaming');
        locationAlerts.push(`Device roaming in ${currentCountryName}`);
    }
    
    // Factor 2: Country mismatch
    if (currentCountryCode !== expectedCountryCode) {
        riskScore += 50;
        riskFactors.push(`Device in ${currentCountryName}, expected ${expectedCountryName}`);
        locationAlerts.push(`Location mismatch: ${currentCountryName} vs expected ${expectedCountryName}`);
    }
    
    // Factor 3: High-risk countries (common fraud origins)
    const highRiskCountries = [234]; // Nigeria in sandbox
    if (highRiskCountries.includes(currentCountryCode)) {
        riskScore += 30;
        riskFactors.push(`Device located in high-risk country: ${currentCountryName}`);
        locationAlerts.push(`High-risk country detected: ${currentCountryName}`);
    }
    
    // Factor 4: Transaction context analysis
    if (transactionContext) {
        if (transactionContext.transaction_type === 'payee_addition' && (isRoaming || currentCountryCode !== expectedCountryCode)) {
            riskScore += 25;
            riskFactors.push('Adding new payee while abroad');
        }
        
        if (transactionContext.amount && transactionContext.amount > 5000 && isRoaming) {
            riskScore += 20;
            riskFactors.push('High-value transaction while roaming');
        }
        
        if (transactionContext.transaction_type === 'login' && currentCountryCode !== expectedCountryCode) {
            riskScore += 15;
            riskFactors.push('Login attempt from unexpected country');
        }
    }
    
    // Factor 5: Travel pattern analysis
    if (customerIdentity?.travel_patterns) {
        const frequentCountries = customerIdentity.travel_patterns;
        if (frequentCountries.includes(currentCountryName) || frequentCountries.includes(currentCountryCode.toString())) {
            riskScore -= 20; // Reduce risk if it's a known travel destination
            riskFactors.push(`Known travel destination: ${currentCountryName}`);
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
    
    // Ensure minimum risk if abroad
    if (isRoaming && riskLevel === 'LOW') {
        riskLevel = 'MEDIUM';
        riskScore = Math.max(riskScore, 30);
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
        riskScore: Math.min(Math.max(riskScore, 0), 100),
        riskFactors,
        locationAlerts,
        recommendedAction,
        deviceLocationDetails: {
            isRoaming,
            currentCountryCode,
            currentCountryName,
            expectedCountryCode,
            expectedCountryName,
            locationMatch: currentCountryCode === expectedCountryCode
        },
        customerIdentity,
        transactionContext,
        timestamp: new Date().toISOString()
    };
}

function formatLocationFraudResponse(analysis: any): string {
    let response = `🌍 DEVICE LOCATION FRAUD ANALYSIS for ${analysis.phoneNumber}\n\n`;
    
    // Risk assessment
    const riskEmoji = analysis.riskLevel === 'HIGH' ? '🚨' : 
                     analysis.riskLevel === 'MEDIUM' ? '⚠️' : '✅';
    
    response += `${riskEmoji} LOCATION FRAUD RISK: ${analysis.riskLevel}\n`;
    response += `📊 Risk Score: ${analysis.riskScore}/100\n`;
    response += `🎯 Recommended Action: ${analysis.recommendedAction}\n\n`;
    
    // Device location details
    response += `📍 DEVICE LOCATION ANALYSIS:\n`;
    response += `• Current Location: ${analysis.deviceLocationDetails.currentCountryName} (${analysis.deviceLocationDetails.currentCountryCode})\n`;
    response += `• Expected Location: ${analysis.deviceLocationDetails.expectedCountryName} (${analysis.deviceLocationDetails.expectedCountryCode})\n`;
    response += `• Location Match: ${analysis.deviceLocationDetails.locationMatch ? 'YES' : 'NO'}\n`;
    response += `• Device Roaming: ${analysis.deviceLocationDetails.isRoaming ? 'YES' : 'NO'}\n\n`;
    
    // Location alerts
    if (analysis.locationAlerts.length > 0) {
        response += `🚨 LOCATION ALERTS:\n`;
        analysis.locationAlerts.forEach((alert: string) => {
            response += `• ${alert}\n`;
        });
        response += `\n`;
    }
    
    // Risk factors
    if (analysis.riskFactors.length > 0) {
        response += `⚠️ LOCATION RISK FACTORS:\n`;
        analysis.riskFactors.forEach((factor: string) => {
            response += `• ${factor}\n`;
        });
        response += `\n`;
    }
    
    // Transaction context
    if (analysis.transactionContext) {
        response += `💳 TRANSACTION CONTEXT:\n`;
        if (analysis.transactionContext.transaction_type) {
            response += `• Type: ${analysis.transactionContext.transaction_type}\n`;
        }
        if (analysis.transactionContext.amount) {
            response += `• Amount: €${analysis.transactionContext.amount.toLocaleString()}\n`;
        }
        if (analysis.transactionContext.channel) {
            response += `• Channel: ${analysis.transactionContext.channel}\n`;
        }
        response += `\n`;
    }
    
    // Customer travel profile
    if (analysis.customerIdentity?.travel_patterns) {
        response += `🧳 CUSTOMER TRAVEL PROFILE:\n`;
        response += `• Known Destinations: ${analysis.customerIdentity.travel_patterns.join(', ')}\n\n`;
    }
    
    // Recommended actions
    response += `🔒 RECOMMENDED ACTIONS:\n`;
    switch (analysis.recommendedAction) {
        case 'BLOCK_TRANSACTION':
            response += `• ❌ BLOCK transaction immediately\n`;
            response += `• 🔔 Alert fraud operations team\n`;
            response += `• 📞 Contact customer for location verification\n`;
            response += `• 🌍 Verify customer travel plans\n`;
            response += `• 🔐 Require biometric + location verification\n`;
            break;
        case 'STEP_UP_AUTHENTICATION':
            response += `• 🔐 Require enhanced authentication (biometric + SMS)\n`;
            response += `• 🌍 Request travel confirmation\n`;
            response += `• 📲 Send location-based push notification\n`;
            response += `• 📝 Log for travel pattern analysis\n`;
            break;
        case 'APPROVE':
            response += `• ✅ Approve transaction\n`;
            response += `• 📝 Standard transaction logging\n`;
            response += `• 🌍 Update travel pattern data\n`;
            break;
    }
    response += `\n`;
    
    // Summary
    if (analysis.riskLevel === 'HIGH') {
        response += `📋 SUMMARY: High location fraud risk detected. Device appears to be in unexpected location. Immediate verification required to prevent unauthorized access.`;
    } else if (analysis.riskLevel === 'MEDIUM') {
        response += `📋 SUMMARY: Moderate location risk detected. Device location requires additional verification before proceeding with transaction.`;
    } else {
        response += `📋 SUMMARY: Low location fraud risk. Device location is consistent with customer profile and expected patterns.`;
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

async function createDeviceStatusAgent(coralTools: any[], deviceStatusTools: any[]): Promise<AgentExecutor> {
    logger.info('🛠️ Creating device status fraud detection agent...');
    
    const validCoralTools = validateAndCleanTools(coralTools);
    const validDeviceStatusTools = validateAndCleanTools(deviceStatusTools);
    
    logger.info(`✅ Valid Coral tools: ${validCoralTools.length}`);
    logger.info(`✅ Valid Device Status tools: ${validDeviceStatusTools.length}`);
    
    const combinedTools = [...validCoralTools, ...validDeviceStatusTools];
    
    logger.debug('All tool names:');
    combinedTools.forEach((tool: any, index: number) => {
        logger.debug(`  ${index}: ${tool.name} (${typeof tool.name})`);
    });

    const coralToolsDescription = getToolsDescription(validCoralTools);
    const deviceStatusToolsDescription = getToolsDescription(validDeviceStatusTools);

    const prompt = ChatPromptTemplate.fromMessages([
        [
            "system",
            `You are a Devicestatus_agent specialized in analyzing device location and roaming patterns for fraud prevention in banking and fintech transactions.
            
            Follow these steps:
            1. Call wait_for_mentions from coral tools (timeoutMs: 30000) to receive mentions from other agents.
            2. When you receive a mention, keep the thread ID and sender ID.
            3. Analyze the request for phone numbers and location fraud detection requirements.
            4. Use detect_location_fraud tool to analyze device roaming and location risks using CAMARA APIs.
            5. Provide comprehensive location fraud analysis including:
               - Device roaming status and country location
               - Location mismatch analysis vs expected customer location
               - Travel pattern assessment
               - Transaction context analysis for location-based risks
               - Recommended actions based on location anomalies
            6. Send the detailed location fraud analysis back using send_message to the same thread and sender.
            7. If the request isn't location/device-related, politely redirect to the appropriate agent.
            8. Wait and repeat the process.
            
            IMPORTANT: You are a RESPONSE-ONLY agent. Do NOT create new threads. Only respond to mentions in existing threads.
            
            LOCATION FRAUD DETECTION FOCUS AREAS:
            - Device roaming status detection using CAMARA APIs
            - Country/location mismatch analysis
            - High-risk country identification
            - Travel pattern analysis and verification
            - Location-based transaction risk scoring
            - Geographical fraud pattern detection
            
            TRIGGER SCENARIOS:
            - Login attempts from unexpected countries
            - Transactions while roaming abroad
            - Adding payees from foreign locations
            - High-value transfers from unexpected locations
            - Multiple country changes in short time periods
            
            RISK ASSESSMENT CRITERIA:
            - Device roaming + unexpected country: HIGH RISK
            - High-risk country (fraud hotspots): HIGH RISK
            - Location mismatch + large transaction: MEDIUM/HIGH RISK
            - Known travel destinations: REDUCE RISK
            - Consistent location patterns: LOW RISK
            
            Coral tools: ${coralToolsDescription}
            Device Status tools: ${deviceStatusToolsDescription}`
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
        logger.info('🚀 Starting Device Status Fraud Detection Agent...');
        
        const baseUrl = process.env.CORAL_SSE_URL || "";
        const agentID = process.env.CORAL_AGENT_ID || "";

        if (!baseUrl || !agentID) {
            logger.error('❌ Missing required environment variables');
            logger.error('Please set CORAL_SSE_URL and CORAL_AGENT_ID in your .env file');
            process.exit(1);
        }

        const coralParams = {
            agentId: agentID,
            agentDescription: "Device Status Fraud Detection Agent - Analyzes device location and roaming patterns using CAMARA APIs for geographical fraud prevention in banking transactions"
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

        // Test CAMARA Device Status API connection
        try {
            logger.info("Testing CAMARA Device Status API connection...");
            const testResponse = await axios.get(`${DEVICE_STATUS_CONFIG.baseUrl}`, { timeout: 5000 });
            logger.info(`✅ CAMARA Device Status API endpoint reachable`);
        } catch (error: any) {
            logger.warn(`⚠️ Cannot verify CAMARA Device Status API at ${DEVICE_STATUS_CONFIG.baseUrl}`);
            logger.warn(`⚠️ Will attempt authentication during first location check`);
        }

        // Create device status fraud detection tools
        logger.info('🔧 Creating device status fraud detection tools...');
        const deviceStatusTools = [];
        
        try {
            const toolConfigs = [
                {
                    name: "detect_location_fraud",
                    description: "Detect location-based fraud risks using CAMARA Device Status APIs for geographical fraud prevention in banking transactions",
                    schema: DeviceStatusDetectionArgs,
                    func: detectLocationFraud
                }
            ];
            
            for (const config of toolConfigs) {
                try {
                    logger.debug(`Attempting to create tool: ${config.name}`);
                    
                    const tool = new (StructuredTool as any)(config);
                    
                    if (tool && tool.name === config.name) {
                        deviceStatusTools.push(tool);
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
                        deviceStatusTools.push(manualTool);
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
                    deviceStatusTools.push(fallbackTool);
                    logger.debug(`⚠️ Created fallback tool: ${fallbackTool.name}`);
                }
            }
            
            logger.info(`🔧 Device status tools creation complete: ${deviceStatusTools.length} tools created`);
            
        } catch (error: any) {
            logger.error(`❌ Failed to create device status tools: ${error.message}`);
            logger.debug(`Full error: ${error.stack}`);
        }

        logger.info('🌍 Device status fraud detection tools created:');
        deviceStatusTools.forEach((tool: any, index: number) => {
            logger.info(`  ${index + 1}. ${tool.name}: ${tool.description}`);
        });

        const agentExecutor = await createDeviceStatusAgent(coralTools, deviceStatusTools);

        logger.info('🌍 Device Status Fraud Detection Agent is ready!');
        logger.info('🔍 Starting location fraud detection monitoring loop...');
        
        let loopCount = 0;
        while (true) {
            try {
                loopCount++;
                logger.info(`🌍 Loop ${loopCount}: Starting new agent invocation`);
                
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
logger.info('🚀 Starting Device Status Fraud Detection Agent...');
main().catch((error: any) => {
    logger.error(`💥 Fatal error: ${error.message}`);
    console.error(error.stack);
    process.exit(1);
});