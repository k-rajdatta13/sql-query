"""Gradio web UI. Run: python app.py  ->  open http://127.0.0.1:7860"""
import gradio as gr

from utils.chatbot import ChatBot
from utils.ui_settings import UISettings
from utils.upload_file import UploadFile

with gr.Blocks(title="SQL Query Assistant") as demo:
    gr.Markdown("## SQL Query Assistant: ask your database questions in plain English")
    with gr.Row():
        chatbot = gr.Chatbot([], type="messages", height=500, label="Chat")
        chatbot.like(UISettings.feedback, None, None)
    with gr.Row():
        input_txt = gr.Textbox(lines=3, scale=8, container=False,
                               placeholder="e.g. What was the total revenue in 2019 for Delhi NCR?")
    with gr.Row():
        text_submit_btn = gr.Button(value="Submit text", variant="primary")
        upload_btn = gr.UploadButton("📁 Upload CSV or XLSX files",
                                     file_types=[".csv", ".xlsx"], file_count="multiple")
        app_functionality = gr.Dropdown(label="App functionality",
                                        choices=["Chat", "Process files"], value="Chat")
        chat_type = gr.Dropdown(
            label="Chat type",
            choices=["Q&A with stored SQL-DB",
                     "Q&A with stored CSV/XLSX SQL-DB",
                     "RAG with stored CSV/XLSX ChromaDB",
                     "Q&A with Uploaded CSV/XLSX SQL-DB"],
            value="Q&A with stored SQL-DB")
        gr.ClearButton([input_txt, chatbot])

    upload_btn.upload(fn=UploadFile.run_pipeline,
                      inputs=[upload_btn, chatbot, app_functionality],
                      outputs=[input_txt, chatbot], queue=False)
    for trigger in (input_txt.submit, text_submit_btn.click):
        trigger(fn=ChatBot.respond,
                inputs=[chatbot, input_txt, chat_type, app_functionality],
                outputs=[input_txt, chatbot])

if __name__ == "__main__":
    demo.launch()
