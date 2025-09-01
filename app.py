import streamlit as st
import time
from src.ai_agent import SmartLibrarian
from src.content_filter import ContentFilter   # ✅ Added

# Page configuration
st.set_page_config(
    page_title="Smart Librarian AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
    }
    .assistant-message {
        background-color: #f1f8e9;
        border-left: 4px solid #4caf50;
    }
    .example-button {
        margin: 0.2rem;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def initialize_librarian():
    """Initialize the Smart Librarian (cached to avoid reloading)"""
    return SmartLibrarian()

@st.cache_resource
def initialize_filter():
    """Initialize the moderation filter (cached)"""
    return ContentFilter()

def process_user_query(query: str):
    """Handle filtering + librarian response"""
    filter = st.session_state.filter
    is_ok, response = filter.filter_message(query)

    if not is_ok:
        with st.chat_message("assistant"):
            st.warning("⚠️ Sorry, I can’t process that message.")
            st.caption(response)

            details = filter.get_moderation_details(query)
            if details and details["flagged"]:
                flagged_cats = [
                    cat for cat, flagged in details["categories"].items() if flagged
                ]
                if flagged_cats:
                    st.markdown("**🚫 Flagged categories:** " + ", ".join(flagged_cats))

        st.session_state.messages.append(
            {"role": "assistant", "content": "⚠️ Message blocked by moderation filter."}
        )
        return

    # Safe → continue with recommendations
    with st.chat_message("assistant"):
        with st.spinner("🔍 Searching for perfect book recommendations..."):
            try:
                response = st.session_state.librarian.chat_with_librarian(query)
                st.write(response)
                st.session_state.messages.append({"role": "assistant", "content": response})
            except Exception as e:
                error_msg = f"❌ Sorry, I encountered an error: {e}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})

def main():
    # Header
    st.markdown('<h1 class="main-header">📚 Smart Librarian AI</h1>', unsafe_allow_html=True)
    st.markdown("### Your AI-powered book recommendation assistant")
    
    # Sidebar with information
    with st.sidebar:
        st.header("📖 About Smart Librarian")
        st.write("""
        I'm your AI librarian assistant! I can help you discover books based on:
        
        🎯 **Themes**: friendship, magic, adventure, romance, mystery
        
        📚 **Genres**: fantasy, sci-fi, thriller, literary fiction
        
        💭 **Moods**: uplifting, dark, mysterious, inspiring
        
        ✨ **Specific requests**: "books like Harry Potter", "authors similar to..."
        """)
        
        st.header("💡 Quick Examples")
        example_queries = [
            "Vreau o carte despre prietenie și magie",
            "Ce recomanzi pentru povești de război?",
            "Caut ceva romantic și clasic",
            "Vreau o distopie despre supraveghere",
            "Something with strong friendships",
            "Psychological thriller recommendations"
        ]
        
        for query in example_queries:
            if st.button(f'"{query}"', key=f"example_{hash(query)}", help="Click to use this example"):
                st.session_state.example_query = query
    
    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    if "librarian" not in st.session_state:
        with st.spinner("🔄 Initializing Smart Librarian..."):
            try:
                st.session_state.librarian = initialize_librarian()
                st.success("✅ Smart Librarian ready!")
            except Exception as e:
                st.error(f"❌ Error initializing: {e}")
                st.error("Please check your OpenAI API key and database setup.")
                st.stop()

    if "filter" not in st.session_state:
        with st.spinner("🔄 Initializing moderation filter..."):
            try:
                st.session_state.filter = initialize_filter()
                st.success("✅ Moderation filter ready!")
            except Exception as e:
                st.error(f"❌ Error initializing filter: {e}")
                st.stop()
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
    
    # Handle example query from sidebar
    if hasattr(st.session_state, 'example_query'):
        query = st.session_state.example_query
        del st.session_state.example_query
        st.session_state.messages.append({"role": "user", "content": query})
        
        with st.chat_message("user"):
            st.write(query)
        
        process_user_query(query)
    
    # Chat input
    if prompt := st.chat_input("What kind of book are you looking for? 📖"):
        # Display user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)
        
        process_user_query(prompt)
    
    # Footer
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("🗑️ Clear Chat History"):
            st.session_state.messages = []
            st.rerun()
    
    with col2:
        st.write("📊 **Database**: ChromaDB with OpenAI embeddings")
    
    with col3:
        st.write("🤖 **AI Model**: GPT-4o-mini with function calling")

if __name__ == "__main__":
    main()
