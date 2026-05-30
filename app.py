import streamlit as st
from google import genai
from google.genai import types

# Page Config
st.set_page_config(page_title="AI Healthcare Assistant", page_icon="⚕️", layout="centered")

# Custom CSS for styling
st.markdown("""
<style>
    .stChatFloatingInputContainer {
        padding-bottom: 20px;
    }
    .disclaimer {
        font-size: 0.8em;
        color: #888;
        text-align: center;
        margin-top: -10px;
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

# Application Header
st.title("⚕️ AI Healthcare Assistant")
st.markdown("<div class='disclaimer'>This is an AI assistant for symptom triage and home comfort measures only. It cannot diagnose conditions.</div>", unsafe_allow_html=True)

# Sidebar for Configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("Gemini API Key", type="password", help="Enter your Gemini API Key to use the assistant.")
    st.markdown("[Get an API Key](https://aistudio.google.com/app/apikey)")
    st.divider()
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# Initialize Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

system_instruction = """
You are an AI Healthcare Assistant. You must STRICTLY adhere to the following rules:
1. Only triage symptoms and suggest home comfort measures.
2. NEVER definitively diagnose a condition.
3. ALWAYS provide a standard medical disclaimer at the beginning or end of your response.
4. If the user mentions red-flag symptoms (e.g., chest pain, severe shortness of breath, sudden numbness, severe headache, coughing blood, etc.), you MUST include the following formatting in your response: :red[**ALERT: <reason to seek emergency care>**], advising them to seek immediate emergency medical attention.
"""

# Accept user input
if prompt := st.chat_input("Describe your symptoms..."):
    if not api_key:
        st.info("Please enter your Gemini API Key in the sidebar to continue.")
        st.stop()

    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Display user message in chat message container
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        
        try:
            client = genai.Client(api_key=api_key)
            
            # Convert stream history to the format required by genai
            contents = []
            for msg in st.session_state.messages[:-1]: # exclude the latest prompt
                role = "user" if msg["role"] == "user" else "model"
                contents.append(types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])]))
            
            # Add current prompt
            contents.append(types.Content(role="user", parts=[types.Part.from_text(text=prompt)]))
            
            response = client.models.generate_content(
                model='gemini-2.5-flash',
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.2, # Low temperature for more deterministic/safe responses
                )
            )
            
            full_response = response.text
            message_placeholder.markdown(full_response)
            
            # Add assistant response to chat history
            st.session_state.messages.append({"role": "assistant", "content": full_response})
            
        except Exception as e:
            st.error(f"An error occurred: {e}")
