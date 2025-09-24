# Coral Protocol: Telecom Use Case

A telecommunications network experiences high packet loss in a specific cell (a coverage area served by a base station). Instead of manual troubleshooting, three specialized AI agents work together to identify and resolve the problem.

## Prerequisites

- Node.js 18+
- Python 3.8+
- Java 11+
- Yarn
- uv (Python package manager)

## Quick Start

1. **Clone repository**
   ```bash
   git clone git@github.com:Pranav-7/Coral-Telecom.git
   cd Coral-Telecom
   ```

2. **Setup agents**
   ```bash
   # Network Fault Agent
   cd Coral-Networkfault-agent
   cp .env_sample .env
   # Add OPENAI_API_KEY to .env
   npm install
   cd ..
   
   # Security Monitoring Agent  
   cd Coral-SecurityMoni-agent
   cp .env_sample .env
   # Add OPENAI_API_KEY to .env
   npm install
   cd ..
   
   # RAN Optimization Agent
   cd Coral-RANopti-agent  
   cp .env_sample .env
   # Add OPENAI_API_KEY to .env
   npm install
   cd ..
   
   # Interface Agent
   cd Coral-Interface-Agent
   cp .env_sample .env  
   # Add MODEL_API_KEY to .env
   uv sync
   chmod +x run_agent.sh  # Linux/macOS only
   cd ..
   ```

3. **Start services**
   ```bash
   # API Server
   cd telecom-api-server
   npm install
   npm start &
   cd ..
   
   # Core Server  
   cd coral-server
   chmod +x gradlew  # Linux/macOS only
   ./gradlew run &
   cd ..
   
   # Web Interface
   cd coral-studio
   yarn install  
   yarn dev

   Open http://localhost:5173/
   ```

4. **Access application**
   - Create a new session (Reference: https://drive.google.com/file/d/16CjR6tJPKVW8p9RkLJdfGGMVVuF6Pppi/view?usp=sharing)
   - Query agents: `ask network agent for network performance of cell 001`
