!pip install gradio pdfplumber gTTS google-generativeai

import gradio as gr
from google import genai
from google.genai import types
from gtts import gTTS
import pdfplumber
import tempfile
import os
import re

# ============= CONFIG =============
GOOGLE_API_KEY = "AIzaSyD4U3uHYkqQjavcVi4kowtnL1lXCSFgpI4"
client = genai.Client(api_key=GOOGLE_API_KEY)

LANG_MAP = {"English": "en", "Hindi": "hi", "Telugu": "te"}
INTERVIEW_TYPES = ["HR", "Technical", "Managerial", "Academic"]
LEVELS = ["Entry-Level", "Intermediate", "Senior"]

# ============= CORE LOGIC =============
def extract_resume_text(pdf_path):
    if not pdf_path:
        return ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    except Exception as e:
        return f"Error reading PDF: {e}"

def evaluate_resume_ats(resume_text, interview_type, level):
    """Gemini evaluates resume like an ATS."""
    if not resume_text.strip():
        return "No resume text found.", 0

    prompt = f"""
You are an expert ATS evaluator.
Evaluate this resume for a {level} {interview_type} position.
Rate on a scale of 0–100 and give short feedback.

Resume:
{resume_text}
"""
    try:
        response = client.models.generate_content(model="gemini-2.0-flash", contents=[prompt])
        text = response.text.strip()
        match = re.search(r'(\d{1,3})', text)
        score = min(max(int(match.group(1)), 0), 100) if match else 70
        return text, score
    except Exception as e:
        return f"Error evaluating resume: {e}", 0

def speak_text(text, language):
    tts_lang = LANG_MAP.get(language, "en")
    tts = gTTS(text, lang=tts_lang)
    temp_audio = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    tts.save(temp_audio.name)
    return temp_audio.name

def generate_question(history, language, interview_type, level, resume_text):
    prompt = f"""
You are a professional {interview_type} interviewer conducting a {level} interview.
Continue the conversation by asking the next most relevant question in {language}.
Ask only one question at a time.

Resume Summary:
{resume_text}

Conversation so far:
{history}
"""
    response = client.models.generate_content(model="gemini-2.0-flash", contents=[prompt])
    return response.text.strip()

def transcribe_audio(audio_path):
    if not audio_path:
        return ""
    try:
        with open(audio_path, "rb") as f:
            audio_bytes = f.read()
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=[
                "Transcribe this audio clearly to text.",
                types.Part.from_bytes(audio_bytes, mime_type="audio/wav"),
            ],
        )
        return response.text.strip()
    except Exception as e:
        return f"Error transcribing: {e}"

# ============= GRADIO INTERFACE (Improved UI) =============
with gr.Blocks(theme=gr.themes.Soft(primary_hue="teal", secondary_hue="amber")) as demo:
    gr.Markdown("""
    # 🎤 AI Voice Interviewer (with ATS Resume Evaluation)
    Speak → AI listens → Understands → Asks next question automatically  
    Multilingual • Adaptive • Resume-aware • Professionally Evaluated
    """)

    with gr.Row():
        with gr.Column(scale=1):
            interview_type = gr.Dropdown(label="Interview Type", choices=INTERVIEW_TYPES, value="HR")
            level = gr.Dropdown(label="Level", choices=LEVELS, value="Entry-Level")
            language = gr.Dropdown(label="Language", choices=list(LANG_MAP.keys()), value="English")
            resume = gr.File(label="Upload Resume (PDF)", file_count="single", type="filepath")

            ats_button = gr.Button("📄 Evaluate Resume (ATS Score)", variant="secondary")
            start_btn = gr.Button("🎙 Start Interview", variant="primary")

        with gr.Column(scale=2):
            # ==== ATS Section ====
            with gr.Group():
                gr.Markdown("### 🧾 ATS Evaluation Result")
                ats_feedback = gr.Textbox(label="Feedback", interactive=False, lines=5)
                ats_score = gr.Slider(label="📊 ATS Score (0-100)", minimum=0, maximum=100, step=1, interactive=False)

            # ==== AI Response Section (Styled like ATS) ====
            with gr.Group():
                gr.Markdown("### 🤖 AI Interview Response")
                ai_text = gr.Textbox(label="🧠 AI Question", interactive=False, lines=3)
                ai_audio = gr.Audio(label="🔊 AI Speaking", type="filepath", interactive=False)

            # ==== User Answer ====
            mic_input = gr.Audio(
                label="🎤 Your Answer (Record → Stop → Auto Next)",
                type="filepath",
                interactive=True,
            )

    conversation_state = gr.State("")
    resume_text_state = gr.State("")

    # === Evaluate Resume ===
    def evaluate_resume_action(resume, interview_type, level):
        resume_text = extract_resume_text(resume)
        feedback, score = evaluate_resume_ats(resume_text, interview_type, level)
        return feedback, score, resume_text

    ats_button.click(
        fn=evaluate_resume_action,
        inputs=[resume, interview_type, level],
        outputs=[ats_feedback, ats_score, resume_text_state],
    )

    # === Start Interview ===
    def start_interview(language, interview_type, level, resume_text):
        first_q = generate_question("", language, interview_type, level, resume_text)
        first_audio = speak_text(first_q, language)
        return first_q, first_audio, first_q

    start_btn.click(
        fn=start_interview,
        inputs=[language, interview_type, level, resume_text_state],
        outputs=[ai_text, ai_audio, conversation_state],
    )

    # === Continue Interview Automatically ===
    def continue_interview(audio, language, interview_type, level, resume_text, conversation_state):
        user_text = transcribe_audio(audio)
        new_history = conversation_state + f"\nCandidate: {user_text}"
        next_q = generate_question(new_history, language, interview_type, level, resume_text)
        next_audio = speak_text(next_q, language)
        new_history += f"\nAI: {next_q}"
        return next_q, next_audio, new_history

    mic_input.change(
        fn=continue_interview,
        inputs=[mic_input, language, interview_type, level, resume_text_state, conversation_state],
        outputs=[ai_text, ai_audio, conversation_state],
    )

    gr.Markdown("""
    ---
    ### 🧭 How to Use
    1. Choose *Interview Type, **Level, and **Language*
    2. Upload *Resume (PDF)*
    3. Click *📄 Evaluate Resume (ATS Score)* → View ATS feedback
    4. Click *🎙 Start Interview*
    5. Speak your answer — AI continues automatically
    """)

demo.launch()