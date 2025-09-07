from dotenv import load_dotenv
load_dotenv()

#VoiceBot UI with Gradio
import os
import gradio as gr

from brain_of_bot import encode_image, analyze_image_with_query
from voice_of_patient import transcribe_with_groq
from voice_of_bot import text_to_speech_with_gtts


system_prompt="""You have to act as a professional doctor, I know you are not but this is for learning purpose.   
            What's in this image?. Do you find anything wrong with it medically? 
            If you make a differential, suggest some remedies for them. Donot add any numbers or special characters in 
            your response. Do not use very complex medical terms in your response. Respond in such a way that a normal person can understand.
            Your response should be in one long paragraph. Also always answer as if you are answering to a real person.
            Alaways encourage the patient to see a professional doctor in person for accurate diagnosis and treatment.
            If an image is provided, Donot say 'In the image I see' but say 'With what I see, I think you have ....'
            Dont respond as an AI model in markdown, your answer should mimic that of an actual doctor not an AI bot, 
            Keep your answer concise . No preamble, start your answer right away please"""


def process_inputs(audio_filepath, image_filepath):
    # Step 1: Transcribe speech
    speech_to_text_output = transcribe_with_groq(
        GROQ_API_KEY=os.environ.get("GROQ_API_KEY"), 
        audio_filepath=audio_filepath,
        stt_model="whisper-large-v3"
    )

    # Step 2: Generate doctor response
    if image_filepath:
        doctor_response = analyze_image_with_query(
            query=system_prompt + speech_to_text_output,
            encoded_image=encode_image(image_filepath),
            model="meta-llama/llama-4-scout-17b-16e-instruct"
        )
    else:
        doctor_response = "No image provided for me to analyze"

    # Step 3: Convert response to speech (✅ unique filename)
    voice_of_doctor = text_to_speech_with_gtts(input_text=doctor_response)

    # Step 4: Return all outputs
    return speech_to_text_output, doctor_response, voice_of_doctor


# Create the interface
iface = gr.Interface(
    fn=process_inputs,
    inputs=[
        gr.Audio(sources=["microphone"], type="filepath"),
        gr.Image(type="filepath")
    ],
    outputs=[
        gr.Textbox(label="Speech to Text"),
        gr.Textbox(label="Doctor's Response"),
        gr.Audio(label="Doctor's Voice")  
    ],
    title="AI Doctor with Vision and Voice"
)

iface.launch(debug=True)
