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
    info: (msg: string) => console.log(`[DEVICE-LOCATION-AGENT] ${new Date().toISOString()} - ${msg}`),
    error: (msg: string) => console.error(`[DEVICE-LOCATION-AGENT] ${new Date().toISOString()} - ${msg}`),
    debug: (msg: string) => console.log(`[DEVICE-LOCATION-AGENT] ${new Date().toISOString()} - ${msg}`),
    warn: (msg: string) => console.warn(`[DEVICE-LOCATION-AGENT] ${new Date().toISOString()} - ${msg}`)
};

// Define tool argument schemas using Zod
const DeviceLocationVerificationArgs = z.object({
    phone_number: z.string().describe("Phone number to verify location (e.g., '+34629255833')"),
    expected_coordinates: z.object({
        latitude: z.number().describe("Expected latitude coordinate (e.g., 40.4168 for Madrid)"),
        longitude: z.number().describe("Expected longitude coordinate (e.g., -3.7038 for Madrid)"),
        accuracy: z.number().optional().describe("Accuracy radius in meters (default: 100m)").default(100),
        location_name: z.string().optional().describe("Human-readable location name (e.g., 'Customer Home Address')")
    }).describe("Expected GPS coordinates for verification"),
    customer_profile: z.object({
        name: z.string().optional().describe("Customer full name"),
        registered_address: z.string().optional().describe("Customer registered address"),
        home_coordinates: z.object({
            latitude: z.number().optional(),
            longitude: z.number().optional()
        }).optional().describe("Customer's home coordinates"),
        work_coordinates: z.object({
            latitude: z.number().optional(),
            longitude: z.number().optional()
        }).optional().describe("Customer's work coordinates")
    }).optional().describe("Customer location profile"),
    transaction_context: z.object({
        amount: z.number().optional().describe("Transaction amount"),
        transaction_type: z.string().optional().describe("Type of transaction (transfer/login/payee_addition/branch_visit)"),
        channel: z.string().optional().describe("Transaction channel (mobile_app/web/atm/branch)"),
        claimed_location: z.string().optional().describe("Location customer claims to be at"),
        risk_level: z.string().optional().describe("Pre-assessed risk level (LOW/MEDIUM/HIGH)")
    }).optional().describe("Transaction context requiring location verification")
});

// CAMARA API Configuration for Device Location
const DEVICE_LOCATION_CONFIG = {
    baseUrl: process.env.CAMARA_BASE_URL || 'https://sandbox.opengateway.telefonica.com/apigateway',
    clientId: process.env.DEVICE_LOCATION_CLIENT_ID || 'dda7b08f-2aaa-4362-8d45-4260bfd97470',
    clientSecret: process.env.DEVICE_LOCATION_CLIENT_SECRET || 'e06eaf4f-d978-4af8-9287-e901155a82d7'
};

let accessTokenCache = {
    token: null as string | null,
    expires: 0,
    phoneNumber: null as string | null
};

// Major cities coordinates for reference
const CITY_COORDINATES = {
    'Madrid': { latitude: 40.4168, longitude: -3.7038 },
    'Barcelona': { latitude: 41.3851, longitude: 2.1734 },
    'Valencia': { latitude: 39.4699, longitude: -0.3763 },
    'Seville': { latitude: 37.3891, longitude: -5.9845 },
    'Bilbao': { latitude: 43.2627, longitude: -2.9253 },
    'Paris': { latitude: 48.8566, longitude: 2.3522 },
    'Berlin': { latitude: 52.5200, longitude: 13.4050 },
    'London': { latitude: 51.5074, longitude: -0.1278 }
};

// CAMARA API Integration Functions
async function getAuthRequestId(phoneNumber: string): Promise<string> {
    try {
        logger.debug(`Getting authorization request ID for location verification: ${phoneNumber}...`);
        
        const response = await axios.post(`${DEVICE_LOCATION_CONFIG.baseUrl}/bc-authorize`, 
            new URLSearchParams({
                'login_hint': `tel:${phoneNumber}`,
                'scope': 'dpv:FraudPreventionAndDetection#device-location-read'
            }), 
            {
                headers: {
                    'Content-Type': 'application/x-www-form-urlencoded'
                },
                auth: {
                    username: DEVICE_LOCATION_CONFIG.clientId,
                    password: DEVICE_LOCATION_CONFIG.clientSecret
                },
                timeout: 10000
            }
        );

        logger.debug('Device Location auth request ID received successfully');
        return response.data.auth_req_id;
    } catch (error: any) {
        logger.error(`Error getting device location auth request ID: ${error.response?.data || error.message}`);
        throw new Error(`CAMARA Device Location Auth Failed: ${error.response?.data?.error_description || error.message}`);
    }
}

async function getAccessToken(authReqId: string): Promise<string> {
    try {
        logger.debug('Getting device location access token...');
        
        const response = await axios.post(`${DEVICE_LOCATION_CONFIG.baseUrl}/token`, 
            new URLSearchParams({
                'grant_type': 'urn:openid:params:grant-type:ciba',
                'auth_req_id': authReqId
            }), 
            {
                headers: {
                    'Content-Type': 'application/x-www-form-urlencoded'
                },
                auth: {
                    username: DEVICE_LOCATION_CONFIG.clientId,
                    password: DEVICE_LOCATION_CONFIG.clientSecret
                },
                timeout: 10000
            }
        );

        logger.debug('Device Location access token received successfully');
        return response.data.access_token;
    } catch (error: any) {
        logger.error(`Error getting device location access token: ${error.response?.data || error.message}`);
        throw new Error(`CAMARA Device Location Token Failed: ${error.response?.data?.error_description || error.message}`);
    }
}

async function verifyDeviceLocation(phoneNumber: string, latitude: number, longitude: number, accuracy: number, accessToken: string): Promise<any> {
    try {
        logger.debug(`Verifying device location for ${phoneNumber} at coordinates: ${latitude}, ${longitude} (±${accuracy}m)...`);
        
        const response = await axios.post(`${DEVICE_LOCATION_CONFIG.baseUrl}/location/v0/verify`, 
            {
                ueId: {
                    msisdn: phoneNumber
                },
                latitude: latitude,
                longitude: longitude,
                accuracy: accuracy
            }, 
            {
                headers: {
                    'Authorization': `Bearer ${accessToken}`,
                    'Content-Type': 'application/json'
                },
                timeout: 10000
            }
        );

        logger.debug(`Device location verification result: ${response.data.verificationResult}`);
        return response.data;
    } catch (error: any) {
        logger.error(`Error verifying device location: ${error.response?.data || error.message}`);
        throw new Error(`Device Location Verification Failed: ${error.response?.data?.error_description || error.message}`);
    }
}

// Main device location verification function
async function verifyLocationFraud({ 
    phone_number, 
    expected_coordinates, 
    customer_profile, 
    transaction_context 
}: any): Promise<string> {
    try {
        logger.info(`📍 Starting precise location verification for: ${phone_number}`);
        
        // Check if we need to refresh access token
        const now = Date.now();
        if (!accessTokenCache.token || 
            accessTokenCache.expires < now || 
            accessTokenCache.phoneNumber !== phone_number) {
            
            logger.info('🔑 Obtaining new device location access token...');
            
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

        // Step 3: Verify device location
        const verificationResult = await verifyDeviceLocation(
            phone_number,
            expected_coordinates.latitude,
            expected_coordinates.longitude,
            expected_coordinates.accuracy || 100,
            accessTokenCache.token!
        );
        
        // Analyze location fraud risk
        const fraudAnalysis = analyzeLocationVerificationFraud({
            verificationResult,
            expectedCoordinates: expected_coordinates,
            customerProfile: customer_profile,
            transactionContext: transaction_context,
            phoneNumber: phone_number
        });
        
        return formatLocationVerificationResponse(fraudAnalysis);

    } catch (error: any) {
        logger.error(`❌ Location verification fraud detection failed: ${error.message}`);
        return `Error: Location verification failed for ${phone_number} - ${error.message}`;
    }
}

function analyzeLocationVerificationFraud(data: any): any {
    const { verificationResult, expectedCoordinates, customerProfile, transactionContext, phoneNumber } = data;
    
    // Extract verification details
    const locationVerified = verificationResult.verificationResult === true;
    const expectedLocationName = expectedCoordinates.location_name || 'Expected Location';
    const accuracy = expectedCoordinates.accuracy || 100;
    
    // Calculate fraud risk level
    let riskLevel = 'LOW';
    let riskScore = 0;
    const riskFactors = [];
    const locationAlerts = [];
    const verificationDetails = [];
    
    // Factor 1: Location verification failure
    if (!locationVerified) {
        riskScore += 60;
        riskFactors.push(`Device NOT at expected location: ${expectedLocationName}`);
        locationAlerts.push(`Location verification FAILED for ${expectedLocationName}`);
        verificationDetails.push(`Device is not within ${accuracy}m of expected coordinates`);
    } else {
        verificationDetails.push(`Device successfully verified at ${expectedLocationName} (±${accuracy}m)`);
        riskScore -= 10; // Reduce risk for verified location
    }
    
    // Factor 2: Transaction context analysis
    if (transactionContext) {
        const { transaction_type, amount, claimed_location, risk_level } = transactionContext;
        
        // High-value transactions require stricter location verification
        if (amount && amount > 10000 && !locationVerified) {
            riskScore += 40;
            riskFactors.push(`High-value transaction (€${amount.toLocaleString()}) with location mismatch`);
        } else if (amount && amount > 5000 && !locationVerified) {
            riskScore += 25;
            riskFactors.push(`Significant transaction (€${amount.toLocaleString()}) with location mismatch`);
        }
        
        // Transaction type specific risks
        if (transaction_type === 'branch_visit' && !locationVerified) {
            riskScore += 50;
            riskFactors.push('Claimed branch visit but device not at branch location');
            locationAlerts.push('Branch visit verification failed');
        } else if (transaction_type === 'payee_addition' && !locationVerified) {
            riskScore += 30;
            riskFactors.push('Adding new payee from unverified location');
        } else if (transaction_type === 'login' && !locationVerified) {
            riskScore += 20;
            riskFactors.push('Login attempt from unverified location');
        }
        
        // Customer claimed location vs actual
        if (claimed_location && !locationVerified) {
            riskScore += 25;
            riskFactors.push(`Customer claims to be at ${claimed_location} but location unverified`);
            locationAlerts.push(`Location claim mismatch: ${claimed_location}`);
        }
        
        // Pre-assessed risk escalation
        if (risk_level === 'HIGH' && !locationVerified) {
            riskScore += 30;
            riskFactors.push('High pre-assessed risk confirmed by location mismatch');
        }
    }
    
    // Factor 3: Customer profile analysis
    if (customerProfile) {
        const { registered_address, home_coordinates, work_coordinates } = customerProfile;
        
        // Check if expected coordinates match known customer locations
        let isKnownLocation = false;
        
        if (home_coordinates && 
            Math.abs(home_coordinates.latitude - expectedCoordinates.latitude) < 0.01 &&
            Math.abs(home_coordinates.longitude - expectedCoordinates.longitude) < 0.01) {
            isKnownLocation = true;
            verificationDetails.push('Verification attempted at customer home address');
        }
        
        if (work_coordinates && 
            Math.abs(work_coordinates.latitude - expectedCoordinates.latitude) < 0.01 &&
            Math.abs(work_coordinates.longitude - expectedCoordinates.longitude) < 0.01) {
            isKnownLocation = true;
            verificationDetails.push('Verification attempted at customer work address');
        }
        
        if (isKnownLocation && !locationVerified) {
            riskScore += 35;
            riskFactors.push('Device not at registered customer address');
            locationAlerts.push('Home/Work address verification failed');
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
    
    // Special case: Any location verification failure should be at least MEDIUM risk
    if (!locationVerified && riskLevel === 'LOW') {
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
        verificationDetails,
        recommendedAction,
        locationVerificationResult: {
            verified: locationVerified,
            expectedLocation: expectedLocationName,
            coordinates: {
                latitude: expectedCoordinates.latitude,
                longitude: expectedCoordinates.longitude,
                accuracy: accuracy
            },
            verificationMethod: 'GPS-level coordinate verification'
        },
        customerProfile,
        transactionContext,
        timestamp: new Date().toISOString()
    };
}

function formatLocationVerificationResponse(analysis: any): string {
    let response = `📍 DEVICE LOCATION VERIFICATION ANALYSIS for ${analysis.phoneNumber}\n\n`;
    
    // Risk assessment
    const riskEmoji = analysis.riskLevel === 'HIGH' ? '🚨' : 
                     analysis.riskLevel === 'MEDIUM' ? '⚠️' : '✅';
    
    response += `${riskEmoji} LOCATION VERIFICATION RISK: ${analysis.riskLevel}\n`;
    response += `📊 Risk Score: ${analysis.riskScore}/100\n`;
    response += `🎯 Recommended Action: ${analysis.recommendedAction}\n\n`;
    
    // Location verification results
    response += `🔍 LOCATION VERIFICATION RESULTS:\n`;
    const verificationEmoji = analysis.locationVerificationResult.verified ? '✅' : '❌';
    response += `${verificationEmoji} Location Verified: ${analysis.locationVerificationResult.verified ? 'YES' : 'NO'}\n`;
    response += `📍 Expected Location: ${analysis.locationVerificationResult.expectedLocation}\n`;
    response += `🗺️ Coordinates: ${analysis.locationVerificationResult.coordinates.latitude}, ${analysis.locationVerificationResult.coordinates.longitude}\n`;
    response += `🎯 Accuracy Radius: ±${analysis.locationVerificationResult.coordinates.accuracy} meters\n`;
    response += `🔬 Method: ${analysis.locationVerificationResult.verificationMethod}\n\n`;
    
    // Verification details
    if (analysis.verificationDetails.length > 0) {
        response += `📋 VERIFICATION DETAILS:\n`;
        analysis.verificationDetails.forEach((detail: string) => {
            response += `• ${detail}\n`;
        });
        response += `\n`;
    }
    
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
        if (analysis.transactionContext.claimed_location) {
            response += `• Claimed Location: ${analysis.transactionContext.claimed_location}\n`;
        }
        response += `\n`;
    }
    
    // Customer profile
    if (analysis.customerProfile?.registered_address) {
        response += `🏠 CUSTOMER PROFILE:\n`;
        response += `• Registered Address: ${analysis.customerProfile.registered_address}\n`;
        if (analysis.customerProfile.home_coordinates) {
            response += `• Home Coordinates: ${analysis.customerProfile.home_coordinates.latitude}, ${analysis.customerProfile.home_coordinates.longitude}\n`;
        }
        if (analysis.customerProfile.work_coordinates) {
            response += `• Work Coordinates: ${analysis.customerProfile.work_coordinates.latitude}, ${analysis.customerProfile.work_coordinates.longitude}\n`;
        }
        response += `\n`;
    }
    
    // Recommended actions
    response += `🔒 RECOMMENDED ACTIONS:\n`;
    switch (analysis.recommendedAction) {
        case 'BLOCK_TRANSACTION':
            response += `• ❌ BLOCK transaction immediately\n`;
            response += `• 🔔 Alert fraud operations team\n`;
            response += `• 📞 Contact customer for location verification\n`;
            response += `• 📍 Request customer to verify their current location\n`;
            response += `• 🔐 Require biometric + GPS location verification\n`;
            break;
        case 'STEP_UP_AUTHENTICATION':
            response += `• 🔐 Require enhanced authentication\n`;
            response += `• 📍 Request location confirmation from customer\n`;
            response += `• 📲 Send location-based push notification\n`;
            response += `• 📝 Log for location pattern analysis\n`;
            break;
        case 'APPROVE':
            response += `• ✅ Approve transaction\n`;
            response += `• 📝 Standard transaction logging\n`;
            response += `• 📍 Update customer location patterns\n`;
            break;
    }
    response += `\n`;
    
    // Summary
    if (analysis.riskLevel === 'HIGH') {
        response += `📋 SUMMARY: High location verification risk. Device is not at the expected location. Immediate verification required to prevent unauthorized access.`;
    } else if (analysis.riskLevel === 'MEDIUM') {
        response += `📋 SUMMARY: Moderate location verification risk. Additional authentication recommended before proceeding with transaction.`;
    } else {
        response += `📋 SUMMARY: Location successfully verified. Device is at the expected location with acceptable accuracy.`;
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

async function createDeviceLocationAgent(coralTools: any[], deviceLocationTools: any[]): Promise<AgentExecutor> {
    logger.info('🛠️ Creating device location verification agent...');
    
    const validCoralTools = validateAndCleanTools(coralTools);
    const validDeviceLocationTools = validateAndCleanTools(deviceLocationTools);
    
    logger.info(`✅ Valid Coral tools: ${validCoralTools.length}`);
    logger.info(`✅ Valid Device Location tools: ${validDeviceLocationTools.length}`);
    
    const combinedTools = [...validCoralTools, ...validDeviceLocationTools];
    
    logger.debug('All tool names:');
    combinedTools.forEach((tool: any, index: number) => {
        logger.debug(`  ${index}: ${tool.name} (${typeof tool.name})`);
    });

    const coralToolsDescription = getToolsDescription(validCoralTools);
    const deviceLocationToolsDescription = getToolsDescription(validDeviceLocationTools);

    const prompt = ChatPromptTemplate.fromMessages([
        [
            "system",
            `You are a Devicelocation_agent specialized in precise GPS-level location verification for fraud prevention in banking and fintech transactions.
            
            Follow these steps:
            1. Call wait_for_mentions from coral tools (timeoutMs: 30000) to receive mentions from other agents.
            2. When you receive a mention, keep the thread ID and sender ID.
            3. Analyze the request for phone numbers and precise location verification requirements.
            4. Use verify_location_fraud tool to perform GPS-level location verification using CAMARA APIs.
            5. Provide comprehensive location verification analysis including:
               - Precise GPS coordinate verification results
               - Location accuracy assessment and radius validation
               - Transaction location requirement analysis
               - Customer address verification against device location
               - Recommended actions based on verification results
            6. Send the detailed location verification analysis back using send_message to the same thread and sender.
            7. If the request isn't location verification related, politely redirect to the appropriate agent.
            8. Wait and repeat the process.
            
            IMPORTANT: You are a RESPONSE-ONLY agent. Do NOT create new threads. Only respond to mentions in existing threads.
            
            LOCATION VERIFICATION FOCUS AREAS:
            - GPS-level coordinate verification using CAMARA APIs
            - Customer home/work address verification
            - Bank branch location verification for in-person services
            - Transaction location claim validation
            - Location spoofing detection
            - Accuracy radius analysis for verification confidence
            
            VERIFICATION SCENARIOS:
            - Customer claims to be at home for high-value transfer
            - Branch visit verification for premium services
            - Work location verification for corporate transactions
            - Address confirmation for account changes
            - Emergency location verification for suspicious activity
            
            RISK ASSESSMENT CRITERIA:
            - Location verification FAILED + high-value transaction: HIGH RISK
            - Claimed branch visit but not at branch: HIGH RISK
            - Home address verification failed: MEDIUM/HIGH RISK
            - Multiple location verification failures: HIGH RISK
            - Successful verification at known locations: LOW RISK
            
            AVAILABLE COORDINATES (for reference):
            Madrid: 40.4168, -3.7038
            Barcelona: 41.3851, 2.1734
            Valencia: 39.4699, -0.3763
            Seville: 37.3891, -5.9845
            
            Coral tools: ${coralToolsDescription}
            Device Location tools: ${deviceLocationToolsDescription}`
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
        logger.info('🚀 Starting Device Location Verification Agent...');
        
        const baseUrl = process.env.CORAL_SSE_URL || "";
        const agentID = process.env.CORAL_AGENT_ID || "";

        if (!baseUrl || !agentID) {
            logger.error('❌ Missing required environment variables');
            logger.error('Please set CORAL_SSE_URL and CORAL_AGENT_ID in your .env file');
            process.exit(1);
        }

        const coralParams = {
            agentId: agentID,
            agentDescription: "Device Location Verification Agent - Performs precise GPS-level location verification using CAMARA APIs for fraud prevention in banking transactions, validating customer location claims and detecting location spoofing"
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

        // Test CAMARA Device Location API connection
        try {
            logger.info("Testing CAMARA Device Location API connection...");
            const testResponse = await axios.get(`${DEVICE_LOCATION_CONFIG.baseUrl}`, { timeout: 5000 });
            logger.info(`✅ CAMARA Device Location API endpoint reachable`);
        } catch (error: any) {
            logger.warn(`⚠️ Cannot verify CAMARA Device Location API at ${DEVICE_LOCATION_CONFIG.baseUrl}`);
            logger.warn(`⚠️ Will attempt authentication during first location verification`);
        }

        // Create device location verification tools
        logger.info('🔧 Creating device location verification tools...');
        const deviceLocationTools = [];
        
        try {
            const toolConfigs = [
                {
                    name: "verify_location_fraud",
                    description: "Perform precise GPS-level location verification using CAMARA APIs for fraud prevention in banking transactions",
                    schema: DeviceLocationVerificationArgs,
                    func: verifyLocationFraud
                }
            ];
            
            for (const config of toolConfigs) {
                try {
                    logger.debug(`Attempting to create tool: ${config.name}`);
                    
                    const tool = new (StructuredTool as any)(config);
                    
                    if (tool && tool.name === config.name) {
                        deviceLocationTools.push(tool);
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
                        deviceLocationTools.push(manualTool);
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
                    deviceLocationTools.push(fallbackTool);
                    logger.debug(`⚠️ Created fallback tool: ${fallbackTool.name}`);
                }
            }
            
            logger.info(`🔧 Device location tools creation complete: ${deviceLocationTools.length} tools created`);
            
        } catch (error: any) {
            logger.error(`❌ Failed to create device location tools: ${error.message}`);
            logger.debug(`Full error: ${error.stack}`);
        }

        logger.info('📍 Device location verification tools created:');
        deviceLocationTools.forEach((tool: any, index: number) => {
            logger.info(`  ${index + 1}. ${tool.name}: ${tool.description}`);
        });

        const agentExecutor = await createDeviceLocationAgent(coralTools, deviceLocationTools);

        logger.info('📍 Device Location Verification Agent is ready!');
        logger.info('🔍 Starting location verification monitoring loop...');
        
        let loopCount = 0;
        while (true) {
            try {
                loopCount++;
                logger.info(`📍 Loop ${loopCount}: Starting new agent invocation`);
                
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
logger.info('🚀 Starting Device Location Verification Agent...');
main().catch((error: any) => {
    logger.error(`💥 Fatal error: ${error.message}`);
    console.error(error.stack);
    process.exit(1);
});