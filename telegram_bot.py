from telegram import Update
from telegram.ext import ApplicationBuilder,CommandHandler,MessageHandler, filters, ContextTypes
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from transformers import pipeline
import asyncio
import os

##set RAG pipline
# Load embeddings and FAISS index
print("⏳ Loading model, please wait...")
embeddings = HuggingFaceEmbeddings(
    model_name ="sentence-transformers/all-MiniLM-L6-v2"
)
vectorstore = FAISS.load_local("faiss_index", embeddings,allow_dangerous_deserialization=True)
retriever = vectorstore.as_retriever()
# Local LLM
hf_pipeline = pipeline(
    "text2text-generation",
    model ="google/flan-t5-base",
    max_length = 256
)
llm = HuggingFacePipeline(pipeline=hf_pipeline)
print("✅ Model loaded")
# Prompt
prompt =ChatPromptTemplate.from_template(
    """Use the context below to answer the question.
Context:
{context}

Question:
{question}
"""
)
# RAG Chain
chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
)
print("🤖 Telegram RAG Bot is ready!")

##Bot function
async def start (update: Update, context: ContextTypes.DEFAULT_TYPE):
    welcome_message =(
        "👋 *Welcome to the AI Concepts Q&A Bot!*\n\n"
        "🤖 I can answer your questions about:\n"
        "• Artificial Intelligence\n"
        "• Machine Learning\n"
        "• Deep Learning\n"
        "• Computer Vision\n"
        "• Large Language Models (LLMs)\n"
        "• Retrieval-Augmented Generation (RAG)\n\n"
        "📄 My answers are based on a PDF knowledge base.\n\n"
        "❓ *Please type your question about AI concepts to get started.*"
    )
    await update.message.reply_text(
        welcome_message,
        parse_mode="Markdown"
    )
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_message  = update.message.text
    #Link the message with RAG
    loop = asyncio.get_event_loop()
    answer = await loop.run_in_executor(None, chain.invoke,user_message )#it gets answer from pdf
    await update.message.reply_text(answer)

#run the bot
if __name__ == "__main__":
    TOKEN =os.getenv("TELEGRAMRAG_BOT_TOKEN")
    if not TOKEN:
        raise ValueError("❌ TELEGRAMRAG_BOT_TOKEN is not set or not loaded")
    app = ApplicationBuilder().token(TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    print ("Bot is running...")
    app.run_polling()