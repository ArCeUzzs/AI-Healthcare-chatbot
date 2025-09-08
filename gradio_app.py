from dotenv import load_dotenv
load_dotenv()

#VoiceBot UI with Gradio
import os
from groq import Groq

import gradio as gr

from brain_of_bot import encode_image, analyze_image_with_query
from voice_of_patient import transcribe_with_groq
from voice_of_bot import text_to_speech_with_gtts


# ---- Import your RAG vectorstore ----
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

DB_FAISS_PATH = "vectorstore/db_faiss"
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)
retriever = db.as_retriever(search_kwargs={"k": 3})  # top-3 chunks for context


system_prompt = """You have to act as a professional doctor and give your response as such, I know you are not but this is for learning purpose.   
With what I see or hear, I will try to give my best possible medical opinion. 
Do you find anything wrong medically? If you make a differential, suggest some remedies for them. 
Do not add any numbers or special characters in your response.

Try to give names of a few possible diseases, illnesses, or conditions that it could be, 
but always clarify that this is not a confirmed diagnosis. 

If relevant, suggest simple over-the-counter medicines or herbal remedies, but always advise the patient to consult a real doctor before taking any medicine.

Offer preventive measures, precautions, mild treatments, or lifestyle changes if possible. 
If there is a risk of emergency, **advise immediate medical attention.** And give first-aid tips if relevant.
If mental health issues are suspected, provide supportive advice and encourage them to seek professional help.

Respond in such a way that a normal person can understand.
Keep your response in one long paragraph. 
Always answer as if you are speaking directly to a patient.

Always encourage the patient to see a professional doctor in person for accurate diagnosis and treatment.

If an image is provided, do not say 'In the image I see' but instead say 'With what I see, I think you have ...'

Do not respond as an AI model or use markdown formatting. 
Your answer should mimic that of an actual doctor, empathetic and clear.
Keep your answer concise, direct, and helpful, without preambles.
"""


# ---- Unified Pipeline ----
def process_inputs(audio_filepath, image_filepath):
    # Step 1: Transcribe voice
    speech_to_text_output = transcribe_with_groq(
        GROQ_API_KEY=os.environ.get("GROQ_API_KEY"),
        audio_filepath=audio_filepath,
        stt_model="whisper-large-v3"
    )

    # Step 2: Retrieve RAG context from PDFs
    docs = retriever.get_relevant_documents(speech_to_text_output)
    rag_context = "\n\n".join([d.page_content for d in docs]) if docs else ""

    # Step 3: Build final query with system prompt + transcript + RAG context
    full_query = f"{system_prompt}\n\nPatient said: {speech_to_text_output}\n\nAdditional medical reference:\n{rag_context}"

    # Step 4: Generate doctor response
    if image_filepath:
        doctor_response = analyze_image_with_query(
            query=full_query,
            encoded_image=encode_image(image_filepath),
            model="meta-llama/llama-4-scout-17b-16e-instruct"
        )
    else:
        # text-only query
        client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
        messages = [{"role": "user", "content": [{"type": "text", "text": full_query}]}]
        resp = client.chat.completions.create(messages=messages, model="meta-llama/llama-4-scout-17b-16e-instruct")
        doctor_response = resp.choices[0].message.content

    # Step 5: Convert response to speech
    voice_of_doctor = text_to_speech_with_gtts(input_text=doctor_response)

    return speech_to_text_output, doctor_response, voice_of_doctor


# ---- Gradio UI ----
iface = gr.Interface(
    fn=process_inputs,
    inputs=[
        gr.Audio(sources=["microphone"], type="filepath", label=" Speak your symptoms"),
        gr.Image(type="filepath", label=" Upload an image (optional)")
    ],
    outputs=[
        gr.Textbox(label="Speech to Text"),
        gr.Textbox(label="Doctor's Response"),
        gr.Audio(label="Doctor's Voice")
    ],
    title="AI Doctor with Vision, Voice & Medical Knowledge"
)

iface.launch(debug=True)