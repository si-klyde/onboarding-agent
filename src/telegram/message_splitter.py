import logging
import asyncio
import random
from telegram import Bot
from telegram.constants import ChatAction

logger = logging.getLogger(__name__)

async def send_multipart_message(bot: Bot, chat_id: int, text: str, typing_delay: float = 0.5, send_delay: float = 0.8):
    """
    Splits a message by newline characters and sends each part separately with typing indicators.
    
    Args:
        bot: The Telegram bot instance
        chat_id: The chat ID to send messages to
        text: The full message text to split and send
        typing_delay: Base seconds to show typing indicator before each message
        send_delay: Seconds to wait between sending each message part
    """
    if not text:
        logger.warning("Attempted to send empty message")
        return
    
    # Split the message by newline (or double newline if present)
    if "\n\n" in text:
        # If double newlines exist, split on those first for more natural chunks
        parts = text.split("\n\n")
        # Further split any large chunks by single newlines
        final_parts = []
        for part in parts:
            if len(part) > 100 and "\n" in part:  # Only split large chunks
                final_parts.extend(part.split("\n"))
            else:
                final_parts.append(part)
        parts = final_parts
    else:
        # Otherwise just split on single newlines
        parts = text.split("\n")
    
    # Filter out empty parts
    parts = [part for part in parts if part.strip()]
    
    # Combine very short parts (less than 5 chars) with the next part
    i = 0
    while i < len(parts) - 1:
        if len(parts[i]) < 5:
            parts[i+1] = parts[i] + " " + parts[i+1]
            parts.pop(i)
        else:
            i += 1
    
    logger.info(f"Splitting message into {len(parts)} parts")
    
    for i, part in enumerate(parts):
        # Don't show typing for very first part to avoid delay
        if i > 0:
            # Calculate dynamic typing delay based on message length
            # Formula: base delay + (length-based factor * random variation)
            length_factor = min(len(part) / 50, 3)  # Cap at 3x for very long messages
            random_factor = random.uniform(0.8, 1.2)  # 20% random variation
            dynamic_delay = typing_delay * length_factor * random_factor
            
            # Show typing indicator before sending
            await bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
            
            # Log the calculated delay
            logger.debug(f"Typing delay for part {i} (length: {len(part)}): {dynamic_delay:.2f}s")
            
            # Wait for the calculated typing delay
            await asyncio.sleep(dynamic_delay)
        
        # Send the message part
        await bot.send_message(chat_id=chat_id, text=part.strip())
        
        # Only add delay between parts, not after the last one
        if i < len(parts) - 1:
            # Add some randomness to send delay as well
            random_send_delay = send_delay * random.uniform(0.8, 1.2)
            await asyncio.sleep(random_send_delay)
    
    logger.debug(f"Finished sending multipart message with {len(parts)} parts") 