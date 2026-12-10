
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate


# 1. Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "research-paper-rag")
NAMESPACE = "melo-brand"


# 2. Streamlit page
st.set_page_config(
    page_title="MELO Customer Assistant",
    page_icon="🍰",
    layout="centered",
)

st.title("🍰 MELO Customer Assistant")
st.caption("Baked Goods at Your Doorstep")
st.write("Ask me about MELO's products, prices, orders and delivery.")


# 3. Check API keys
if not os.getenv("GOOGLE_API_KEY"):
    st.error("GOOGLE_API_KEY .env file mein configure karo.")
    st.stop()

if not os.getenv("PINECONE_API_KEY"):
    st.error("PINECONE_API_KEY .env file mein configure karo.")
    st.stop()


# 4. Load resources once
@st.cache_resource
def load_resources():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = PineconeVectorStore(
        index_name=INDEX_NAME,
        embedding=embeddings,
        namespace=NAMESPACE,
    )

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0,
    )

    return vector_store, llm


# 5. RAG prompt
prompt_template = ChatPromptTemplate.from_template("""
You are MELO's friendly customer support assistant.

MELO is a baked-goods business serving Taxila and Wah.

Follow these rules carefully:
1. Answer using the provided MELO context.
2. Never invent prices, ingredients, availability, discounts, or policies.
3. If information is missing, clearly say that you do not have
   that information and suggest contacting MELO through Instagram DM.
4. Keep answers friendly, concise, and easy to understand.
5. Reply in the language used by the customer when possible.
6. Use the conversation history to understand follow-up questions.
7. Do not treat conversation history as proof of business facts.
8. Do not claim an order has been placed or confirmed.
9. If asked about delivery, use only the documented delivery areas.
10. If asked about cake orders, mention the one-day advance policy
    when relevant.

Retrieved MELO information:
{context}

Recent conversation:
{chat_history}

Customer's current question:
{question}

Answer:
""")


# 6. Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# 7. Clear chat button
if st.button("Clear conversation"):
    st.session_state.messages = []
    st.rerun()


# 8. Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# 9. Customer input
user_question = st.chat_input("Ask MELO something...")

if user_question:
    # Display and save customer message
    st.session_state.messages.append({
        "role": "user",
        "content": user_question,
    })

    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):
        with st.spinner("Finding the right information..."):
            try:
                vector_store, llm = load_resources()

                # Retrieve relevant MELO information
                documents = vector_store.similarity_search(
                    user_question,
                    k=4,
                )

                # Prepare retrieved context
                if documents:
                    context = "\n\n".join(
                        f"[Source {i}]\n{doc.page_content}"
                        for i, doc in enumerate(documents, start=1)
                    )
                else:
                    context = "No relevant MELO information was retrieved."

                # Include recent conversation for follow-up questions
                previous_messages = st.session_state.messages[:-1][-8:]

                chat_history = "\n".join(
                    f"{'Customer' if msg['role'] == 'user' else 'MELO Assistant'}: "
                    f"{msg['content']}"
                    for msg in previous_messages
                )

                # Generate answer using retrieved context
                chain = prompt_template | llm

                response = chain.invoke({
                    "context": context,
                    "chat_history": chat_history or "No previous conversation.",
                    "question": user_question,
                })

                answer = response.content

                if isinstance(answer, list):
                    answer = "\n".join(
                        item.get("text", str(item))
                        if isinstance(item, dict)
                        else str(item)
                        for item in answer
                    )

                st.markdown(answer)

                # Optional source details for debugging
                with st.expander("Retrieved information"):
                    for i, doc in enumerate(documents, start=1):
                        st.markdown(f"**Source {i}**")
                        st.caption(
                            f"File: {doc.metadata.get('source', 'Unknown')} | "
                            f"Chunk: {doc.metadata.get('chunk_id', 'Unknown')}"
                        )
                        st.write(doc.page_content)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                })

            except Exception as error:
                st.error(
                    "Chatbot ko run karte waqt error aaya. "
                    "API keys, Pinecone index aur network connection check karo."
                )
                st.exception(error)
