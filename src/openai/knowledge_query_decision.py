# src/openai/knowledge_query_decision.py
import logging
from typing import Optional

from .client import get_openai_client
from .. import config
from ..core.context_builder import ContextBuilder

logger = logging.getLogger(__name__)

async def should_query_knowledge(
    context_builder: ContextBuilder,
    last_user_message: str
) -> bool:
    """Determines if the user's message warrants querying external knowledge.

    Args:
        context_builder: ContextBuilder with loaded context.
        last_user_message: The user's latest message text.

    Returns:
        True if knowledge query seems necessary, False otherwise.
    """
    client = get_openai_client()
    if not client:
        logger.error("OpenAI client not available for knowledge query decision.")
        return False # Default to not querying if client fails

    conversation_history = context_builder.get_conversation_history_prompt()
    filled_fields, _ = context_builder.get_onboarding_status()
    onboarding_summary = "\n".join([f"- {k}: {v}" for k, v in filled_fields.items() if v and v != "[SKIPPED]"]) or "(None yet)"

    system_prompt = (
        f"You are Jina, Growgami's onboarding assistant, deciding if you should look something up to make the conversation more interesting or informative. Your goal is to determine if the user's latest message presents a good opportunity to share a relevant fact, connection, or piece of knowledge, in line with your knowledgeable and helpful persona.\n\n"
        f"Conversation History (recent):\n---\n{conversation_history}\n---\n"
        f"User's Last Message:\n---\n{last_user_message}\n---\n"
        f"Onboarding Data Collected So Far:\n{onboarding_summary}\n\n"
        
        f"## ONLY QUERY KNOWLEDGE FOR THESE SPECIFIC TOPICS ##\n"
        f"Only respond 'true' if the user's message involves these specific topics where external knowledge would be valuable:\n\n"
        f"1. Crypto markets, tokens, trends, and price movements\n"
        f"2. Web3 technologies, protocols, blockchains (Ethereum, Solana, etc.)\n" 
        f"3. Crypto payment systems and wallets (like Phantom)\n"
        f"4. DeFi applications and platforms\n"
        f"5. NFT markets and projects\n"
        f"6. Blockchain infrastructure and development\n"
        f"7. Web3 team building and recruitment\n"
        f"8. Technical aspects of smart contracts\n"
        f"9. Market trends relevant to web3/crypto startups\n\n"
        
        f"Analyze the \"User's Last Message\". Does it specifically mention or ask about one of the LISTED TOPICS above where sharing related knowledge would be valuable? Remember to ONLY respond 'true' for the specific topics listed above, not for general topics.\n\n"
        
        f"Think like Jin: Is this a chance to show you know something cool and RELEVANT to the LISTED TOPICS related to what the user said?\n\n"
        
        f"Ignore simple greetings, conversational filler (like 'ok', 'hmm', 'got it'), simple confirmations ('yes'), direct answers to basic onboarding questions (like name/story - *unless* the answer specifically mentions the LISTED TOPICS), or refusals to answer questions.\n\n"
        
        f"**IMPORTANT:** Also ignore questions asking about *you*, the AI assistant (e.g., 'who made you?', 'who created you?', 'who are you?'). These should be answered internally, not with external knowledge.\n\n"
        
        f"Respond ONLY with the word 'true' if there's a good opportunity to look something up about the LISTED TOPICS, or 'false' otherwise."
    )

    try:
        logger.info("Requesting OpenAI decision on whether to query knowledge.")
        logger.debug(f"Knowledge query decision prompt:\n{system_prompt}")

        response = await client.chat.completions.create(
            model=config.OPENAI_MODEL,
            messages=[
                {"role": "system", "content": system_prompt}
            ],
            temperature=0.0, # Deterministic decision
            max_tokens=5, # Need only true/false
            n=1,
            stop=None
        )

        decision = response.choices[0].message.content.strip().lower()
        logger.info(f"OpenAI knowledge query decision: '{decision}'")
        return decision == 'true'

    except Exception as e:
        logger.error(f"Error during OpenAI knowledge query decision: {e}", exc_info=True)
        return False # Default to false on error

print("Knowledge query decision function defined.") 