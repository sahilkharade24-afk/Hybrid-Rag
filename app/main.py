import gradio as gr
from rag_engine import RAGEngine
import os

# Initialize the RAG Engine
# Pointing to the "data" folder directly to support multiple TXT and PDF files
document_source = "data" 
rag_engine = RAGEngine(document_path=document_source)


def query_rag(query: str):
    response = rag_engine.query(query)
    
    answer = response["answer"]
    sources = response["sources"]
    
    formatted_sources = "### Sources:\n"
    if sources:
        for i, (doc, score) in enumerate(sources):
            formatted_sources += f"**Source {i+1} (Score: {score:.4f}):**\n{doc}\n\n"
    else:
        formatted_sources += "No specific sources found."
        
    return answer, formatted_sources

def refresh_data():
    message = rag_engine.refresh_index()
    return message

# Gradio Interface
with gr.Blocks(title="Advanced Hybrid RAG System") as iface:
    gr.Markdown("# 🚀 Advanced Hybrid RAG System")
    gr.Markdown("Retrieve information and generate answers using a combination of Vector and Keyword search.")
    
    with gr.Row():
        with gr.Column():
            query_input = gr.Textbox(label="Ask a question", placeholder="e.g., What is Hybrid RAG?", lines=2)
            with gr.Row():
                submit_btn = gr.Button("Submit", variant="primary")
                refresh_btn = gr.Button("🔄 Refresh Data", variant="secondary")
            
    with gr.Row():
        with gr.Column():
            answer_output = gr.Markdown(label="Generated Answer")
        with gr.Column():
            sources_output = gr.Markdown(label="Retrieved Sources")
            
    # Popup notification for status
    status_msg = gr.Textbox(label="Status", interactive=False, visible=False)
            
    submit_btn.click(fn=query_rag, inputs=query_input, outputs=[answer_output, sources_output])
    refresh_btn.click(fn=refresh_data, outputs=gr.Textbox(label="Refresh Status"))

if __name__ == "__main__":
    iface.launch(share=False)