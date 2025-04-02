# Growgami Onboarding Agent - Project Requirements Definition

## 1. Project Overview

**Purpose:**  
Develop an intelligent Telegram Bot that guides potential clients and prospective hires through a structured onboarding conversation. The bot collects key information using a series of thoughtfully designed prompts and adapts its interactions based on dynamic memory and knowledge retrieval systems.

**Objectives:**  
- **Engagement:** Initiate and sustain interactive conversations with users.
- **Data Collection:** Gather essential data through a series of prompts covering:
  1. **Full Name**
  2. **Tell Us Your Story**
  3. **Current Situation**
  4. **Primary Goal**
  5. **Available Resources**
  6. **Key Challenges**
  7. **How Can Growgami Help?**
  8. **Telegram Handle (Optional)**
- **Context-Aware Interaction:** Leverage conversation state tracking and memory management to provide personalized responses.
- **Dynamic Knowledge Retrieval:** Enrich conversations using vector RAG, keyword search, and external API calls.
- **Intent & Query Processing:** Use OpenAI APIs for intent detection, embeddings, and query/response processing to ensure that responses are both context-aware and dynamically informed.

**Target Users:**  
- Potential Clients seeking Growgami’s services.  
- Prospective Hires interested in employment opportunities with Growgami.

**Process Flow Overview:**  
1. A user sends a query via the Telegram Bot.  
2. The bot first processes the message using intent detection to classify it as either casual or onboarding related.  
3. Based on the classification, the bot either initiates a guided onboarding conversation or handles it as casual conversation.  
4. The conversation collects required fields and updates its state accordingly.

---

## 2. Core Functionalities

### Conversation Flow & Data Collection

The bot guides users through a structured conversation, asking a series of questions based on the following fields. Each prompt is designed to be clear and engaging:

1. **Full Name**  
   - **Prompt:** "What is your full name?"  
   - **Why:** Simple and direct; helps personalize the experience.

2. **Tell Us Your Story**  
   - **Prompt:** "Share a brief overview of your background or journey. What experiences have brought you here?"  
   - **Why:** Provides a more inviting and descriptive prompt, encouraging users to share context about their personal or professional journey.

3. **Current Situation**  
   - **Prompt:** "What is your current role or situation? (For example, your job title, current project, or stage in your journey)"  
   - **Why:** Clarifies the user's current status by asking for specific context.

4. **Primary Goal**  
   - **Prompt:** "What is your main objective or goal? What are you aiming to achieve right now?"  
   - **Why:** Clearly identifies the user's top priority or ambition.

5. **Available Resources**  
   - **Prompt:** "What resources or assets do you have available? (For example, skills, network, budget, tools, etc.)"  
   - **Why:** Encourages users to consider and share the assets they can leverage.

6. **Key Challenges**  
   - **Prompt:** "What are the main challenges or obstacles you are facing right now?"  
   - **Why:** Frames the question constructively to help identify areas where support is needed.

7. **How Can Growgami Help?**  
   - **Prompt:** "How do you envision Growgami supporting you in achieving your goals or overcoming challenges?"  
   - **Why:** Invites users to articulate their expectations and needs, making it easier to tailor support or services.

8. **Telegram Handle (Optional)**  
   - **Prompt:** "If you’d like to stay connected, please share your Telegram username."  
   - **Why:** Clearly marked as optional to reduce friction for users preferring other communication channels.

**Grace Period for Multi-Message Handling:**  
- The bot will incorporate a grace period of 2–3 seconds between sending messages.  
- **Why:** This delay ensures that if a user sends multiple messages in quick succession (e.g., "hi" followed by "my name is Clyde"), the bot can capture and process the entire context before responding, maintaining conversation continuity and accuracy.

### Intent Detection & Message Classification

- **Early Intent Detection:**  
  - As soon as the Telegram Bot receives a message, it sends the message through the OpenAI intent detection API.
  
- **Classification:**  
  - **Onboarding-Related:** If the message is classified as part of the onboarding process, the bot will trigger the guided data collection flow.
  - **Casual Conversation:** If the message is classified as casual, the bot can respond with a more relaxed, conversational tone without triggering the full onboarding workflow.

- **Placement in the Process:**  
  - Intent detection is executed immediately upon message receipt, ensuring that each incoming message is properly routed before any further processing.

### Conversation State Tracking

- **State Definitions:**
  - **Active:**  
    The ongoing conversation with the user.
  - **Archived:**  
    Conversations where the last message is older than three days.
  - **Completed:**  
    Conversations in which all required fields have been sufficiently answered.
- **State Transitions:**  
  - Automatically update based on time (e.g., archiving after three days) and the completeness of the conversation.

### Memory Management

- **Short-Term Memory:**  
  - Stores the current conversation data.
  - Persisted in a PostgreSQL database for immediate context.
- **Long-Term Memory:**  
  - Archives historical conversation logs.
  - Stored in a Chroma vector database to provide a rich context for future interactions.
- **Data Captured:**  
  - All messages exchanged between the bot and the user, ensuring both immediate context and historical reference are maintained.

### Knowledge Retrieval & API Integrations

- **Dynamic Knowledge Retrieval:**  
  - **Vector RAG & Keyword Search:**  
    For deep contextual insights and quick information lookups.
  - **External Data Enrichment:**  
    Use the Grok API to fetch recent or relevant external data.
  - **Structured Data Requirement:**  
    Data retrieved from the Grok API must be returned in a structured format, as it will be upserted into the knowledge base. This ensures consistency and ease of integration with the long-term knowledge storage system.
  
- **Intent Detection & Query Processing:**  
  - **OpenAI API:**  
    Handles intent detection, generates embeddings, and processes query/response logic. This ensures that the bot’s responses are informed by the most relevant context.
  
- **Orchestration:**  
  - An API-driven approach determines for each user query whether to reference short-term memory, long-term memory, or trigger additional knowledge retrieval.

---

## 3. Implementation Notes

### Technology Stack

- **Backend Development:**  
  - Options include Python (Flask/Django) or Node.js (Express) for the server-side logic.
- **Database Systems:**  
  - **PostgreSQL:** For short-term memory and active conversation data.
  - **Chroma Vector Database:** For long-term memory storage and historical logs.
- **Hosting:**  
  - Cloud-based deployment (e.g., AWS, Google Cloud) to ensure scalability and reliability.

### API Integrations and Memory Handling

- **Telegram API:**  
  - Manage user interactions, messages, and inline keyboards.
- **OpenAI API:**  
  - Utilized for intent detection, generating embeddings, and handling query/response processing.
- **External APIs:**  
  - **Grok API:** Provides supplemental, relevant external data.  
    - **Note:** The data returned must be structured for seamless upsertion into the knowledge base.
  - **Vector RAG & Keyword Search:** Enhance responses with context-driven insights.
- **Integration Strategy:**  
  - Establish secure endpoints to interface with both memory databases.
  - Optimize API calls for performance and reliability in a production environment.

### Data Storage & Security

- **Data Encryption:**  
  - Ensure secure storage and transmission of all user data.
- **Compliance:**  
  - Adhere to data protection regulations (e.g., GDPR) and best practices in data security.
- **Access Controls:**  
  - Secure API endpoints with proper authentication mechanisms.

---

TO IMPLEMENT
1. FIX PINECONE RETRIEVAL
2. PERSONA
3. COMPLETION STATUS RECOGNITION