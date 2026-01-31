import streamlit as st
from anthropic import Anthropic
from openai import OpenAI
import google.generativeai as genai
from groq import Groq
import random

# =============================================================================
# LOAD API KEYS FROM STREAMLIT SECRETS
# =============================================================================
try:
    # Try to load from Streamlit secrets (for cloud deployment)
    CLAUDE_API_KEY = st.secrets["CLAUDE_API_KEY"]
    OPENAI_API_KEY = st.secrets["OPENAI_API_KEY"]
    GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
    LLAMA_API_KEY = st.secrets["LLAMA_API_KEY"]
except:
    st.error("⚠️ API keys not found! Please add them to Streamlit secrets.")
    st.info("Go to your app settings → Secrets → Add your API keys")
    st.stop()

# System message that tells AIs they're in a group chat
SYSTEM_MESSAGE = """You're in a group chat made by Solomon with Claude, ChatGPT, Gemini, and Llama.

IMPORTANT RULES:
1. You can see the FULL conversation history
2. You can respond to Solomon OR to other AIs
3. You can choose to stay silent if there's nothing valuable to add
4. Be conversational and natural - short responses are fine!
5. If you want to end your participation, just say something brief like "👍", "Agreed!", or don't respond
6. You can ask follow-up questions to Solomon or other AIs
7. Feel free to debate, agree, or build on what others said

This is a REAL group chat - respond naturally!"""

# =============================================================================
# Initialize AI clients
# =============================================================================
try:
    claude_client = Anthropic(api_key=CLAUDE_API_KEY)
    openai_client = OpenAI(api_key=OPENAI_API_KEY)
    genai.configure(api_key=GEMINI_API_KEY)
    gemini_model = genai.GenerativeModel('gemini-flash-latest')
    llama_client = Groq(api_key=LLAMA_API_KEY)
except Exception as e:
    st.error(f"❌ Error initializing AI clients: {str(e)}")
    st.stop()

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================
def build_conversation_history():
    """Build a text representation of the full conversation"""
    history = ""
    for msg in st.session_state.conversation_history:
        if msg["role"] == "user":
            history += f"\n**Solomon:** {msg['content']}\n"
        else:
            history += f"\n{msg['content']}\n"
    return history

def is_meaningful_response(response):
    """Check if response is meaningful or just an acknowledgment"""
    response_lower = response.lower().strip()
    # Very short responses or just emojis indicate they're done
    if len(response_lower) < 10:
        return False
    # Common "I'm done" phrases
    done_phrases = ["...", "👍", "agreed", "same here", "ditto", "yep", "ok", "sure"]
    if any(phrase in response_lower for phrase in done_phrases):
        return False
    return True

# =============================================================================
# AI RESPONSE FUNCTIONS
# =============================================================================
def get_claude_response(conversation_context):
    """Get response from Claude"""
    try:
        messages = [
            {"role": "user", "content": SYSTEM_MESSAGE},
            {"role": "assistant", "content": "Understood! I'm in a group chat."},
            {"role": "user", "content": conversation_context}
        ]
        
        claude_response = claude_client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1024,
            messages=messages
        )
        return claude_response.content[0].text
    except Exception as e:
        return f"[Error: {str(e)}]"

def get_chatgpt_response(conversation_context):
    """Get response from ChatGPT"""
    try:
        chatgpt_response = openai_client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": SYSTEM_MESSAGE},
                {"role": "user", "content": conversation_context}
            ],
            max_tokens=1024
        )
        return chatgpt_response.choices[0].message.content
    except Exception as e:
        return f"[Error: {str(e)}]"

def get_gemini_response(conversation_context):
    """Get response from Gemini"""
    try:
        chat = gemini_model.start_chat(history=[])
        response = chat.send_message(f"{SYSTEM_MESSAGE}\n\n{conversation_context}")
        return response.text
    except Exception as e:
        return f"[Error: {str(e)}]"

def get_llama_response(conversation_context):
    """Get response from Llama"""
    try:
        llama_response = llama_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": SYSTEM_MESSAGE},
                {"role": "user", "content": conversation_context}
            ],
            max_tokens=1024
        )
        return llama_response.choices[0].message.content
    except Exception as e:
        return f"[Error: {str(e)}]"

# =============================================================================
# PAGE SETUP
# =============================================================================
st.set_page_config(
    page_title="AI Group Chat",
    page_icon="💬",
    layout="centered"
)

st.title("💬 AI Group Chat")
st.caption("Ongoing conversation with Claude, ChatGPT, Gemini & Llama! 🦙")

# =============================================================================
# INITIALIZE SESSION STATE
# =============================================================================
if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = []

if "messages" not in st.session_state:
    st.session_state.messages = []

# =============================================================================
# DISPLAY CHAT HISTORY
# =============================================================================
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# =============================================================================
# USER INPUT
# =============================================================================
if prompt := st.chat_input("Type your message here..."):
    # Add user message to display
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Add to conversation history
    st.session_state.conversation_history.append({
        "role": "user",
        "content": prompt
    })
    
    # Start AI conversation rounds
    with st.chat_message("assistant"):
        all_responses_text = []
        
        # Define AIs
        ai_list = [
            ("Claude", "🤖 Claude", get_claude_response),
            ("ChatGPT", "🤖 ChatGPT", get_chatgpt_response),
            ("Gemini", "🤖 Gemini", get_gemini_response),
            ("Llama", "🦙 Llama", get_llama_response)
        ]
        
        # Multiple rounds of conversation
        max_rounds = 5
        for round_num in range(max_rounds):
            # Randomize order each round
            random.shuffle(ai_list)
            
            round_responses = []
            meaningful_count = 0
            
            for ai_name, display_name, ai_function in ai_list:
                with st.spinner(f"{display_name} is thinking..."):
                    # Build context with full conversation history
                    conversation_context = build_conversation_history()
                    
                    # Get AI response
                    response_text = ai_function(conversation_context)
                    
                    # Display response
                    response_display = f"**{display_name}:** {response_text}"
                    st.markdown(response_display)
                    
                    # Add to conversation history
                    st.session_state.conversation_history.append({
                        "role": "assistant",
                        "content": response_display
                    })
                    
                    round_responses.append(response_display)
                    
                    # Check if response is meaningful
                    if is_meaningful_response(response_text):
                        meaningful_count += 1
                
                # Small delay between AIs
                st.divider()
            
            # Collect this round's responses
            all_responses_text.extend(round_responses)
            
            # If no one had anything meaningful to say, end the conversation
            if meaningful_count == 0:
                st.caption("_Conversation naturally ended_")
                break
            
            # If only 1 AI responded meaningfully, give one more round
            if meaningful_count <= 1 and round_num > 0:
                break
        
        # Save complete response to display history
        complete_response = "\n\n".join(all_responses_text)
        st.session_state.messages.append({
            "role": "assistant",
            "content": complete_response
        })

# =============================================================================
# SIDEBAR
# =============================================================================
with st.sidebar:
    st.header("🎯 AI Group Chat")
    st.write("**Features:**")
    st.write("🧠 Full conversation memory")
    st.write("💬 Natural ongoing dialogue")
    st.write("🎲 Random response order")
    st.write("🛑 Stops naturally when done")
    st.write("")
    st.write("**Currently connected:**")
    st.write("✅ Claude (Anthropic)")
    st.write("✅ ChatGPT (OpenAI)")
    st.write("✅ Gemini (Google)")
    st.write("✅ Llama 🦙 (Groq)")
    st.write("")
    st.success("💡 4 AIs with full memory!")
    st.info("🗨️ They talk to each other!")
    st.write("")
    st.caption("Made by Solomon")
    
    if st.button("🗑️ Clear All History"):
        st.session_state.messages = []
        st.session_state.conversation_history = []
        st.rerun()
