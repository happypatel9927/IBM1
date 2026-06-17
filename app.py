import gradio as gr
import google.generativeai as genai
import os
from sentence_transformers import SentenceTransformer

# ---- Setup ----
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "")
if GOOGLE_API_KEY:
    genai.configure(api_key=GOOGLE_API_KEY)
    gemini_model = genai.GenerativeModel("gemini-2.0-flash")  # ✅ Fixed model name

sentence_model = SentenceTransformer("all-MiniLM-L6-v2")

# ---- Core Functions ----
def generate_resume(name, target_role, skills, experience, education, projects, achievements):
    if not GOOGLE_API_KEY:
        return "⚠️ Please set GOOGLE_API_KEY in Space secrets!"
    prompt = f"""Create a professional ATS-friendly resume for:
Name: {name}, Target Role: {target_role}, Skills: {skills},
Experience: {experience}, Education: {education},
Projects: {projects}, Achievements: {achievements}
Use action verbs. Quantify achievements. Format professionally."""
    try:
        response = gemini_model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Error: {str(e)}"

def generate_cover_letter(name, skills, company, job_desc, achievements):
    if not GOOGLE_API_KEY:
        return "⚠️ Please set GOOGLE_API_KEY in Space secrets!"
    prompt = f"""Write a compelling 3-paragraph cover letter:
Applicant: {name}, Skills: {skills}, Company: {company},
Job: {job_desc}, Achievement: {achievements}. Under 300 words."""
    try:
        response = gemini_model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Error: {str(e)}"

def generate_bio(name, skills, projects, target_role):
    if not GOOGLE_API_KEY:
        return "⚠️ Please set GOOGLE_API_KEY in Space secrets!"
    prompt = f"""Create portfolio content for:
Name: {name}, Skills: {skills}, Projects: {projects}, Goal: {target_role}
1. 2-line headline  2. 100-word About Me
3. 300-char LinkedIn summary  4. 5 strength bullet points"""
    try:
        response = gemini_model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Error: {str(e)}"

def score_resume_fn(resume_text):
    if not resume_text.strip():
        return "Please paste a resume first!"
    sections = {
        "Contact Info": ["email", "phone", "linkedin", "github"],
        "Skills": ["python", "java", "sql", "skills", "technologies"],
        "Experience": ["experience", "worked", "developed", "led", "managed"],
        "Education": ["bachelor", "b.tech", "degree", "university", "cgpa"],
        "Projects": ["project", "built", "created", "implemented", "designed"]
    }
    resume_lower = resume_text.lower()
    report = ["📊 RESUME QUALITY REPORT", "=" * 35]
    total = 0
    for section, keywords in sections.items():
        found = sum(1 for kw in keywords if kw in resume_lower)
        score = min(found / len(keywords), 1.0) * 10
        total += score
        status = "✅" if score >= 5 else "⚠️"
        report.append(f"{status} {section}: {score:.1f}/10")
    overall = total / len(sections)
    report.insert(2, f"Overall Score: {overall:.1f}/10")
    if overall >= 7:
        report.append("🎉 Excellent resume! Ready to apply.")
    elif overall >= 5:
        report.append("💡 Good start! Add missing sections.")
    else:
        report.append("🔧 Needs work. Fill in all key sections.")
    return "\n".join(report)

# ✅ Fixed — Gradio UI is NOW outside all functions (correct indentation)
with gr.Blocks(title="AI Resume & Portfolio Builder", theme=gr.themes.Soft(primary_hue="blue")) as demo:
    gr.Markdown("# 🚀 AI Resume & Portfolio Builder\n### Powered by Google Gemini + Hugging Face")

    with gr.Tabs():
        with gr.TabItem("📄 Resume Builder"):
            with gr.Row():
                with gr.Column():
                    name = gr.Textbox(label="Full Name", placeholder="Rahul Sharma")
                    target_role = gr.Textbox(label="Target Job Role", placeholder="ML Engineer")
                    skills = gr.Textbox(label="Skills", placeholder="Python, TensorFlow, SQL", lines=2)
                    education = gr.Textbox(label="Education", placeholder="B.Tech CSE, NIT 2024")
                with gr.Column():
                    experience = gr.Textbox(label="Work Experience", lines=3, placeholder="Intern at XYZ")
                    projects = gr.Textbox(label="Projects", lines=3, placeholder="1) Sentiment Analysis")
                    achievements = gr.Textbox(label="Achievements", lines=2, placeholder="Won hackathon")
            gen_resume_btn = gr.Button("✨ Generate Resume", variant="primary", size="lg")
            resume_output = gr.Textbox(label="Generated Resume", lines=20, show_copy_button=True)
            gen_resume_btn.click(generate_resume,
                inputs=[name, target_role, skills, experience, education, projects, achievements],
                outputs=resume_output)

        with gr.TabItem("✉️ Cover Letter"):
            with gr.Row():
                with gr.Column():
                    cl_name = gr.Textbox(label="Your Name")
                    cl_skills = gr.Textbox(label="Your Key Skills", lines=2)
                    cl_achievements = gr.Textbox(label="Your Top Achievement")
                with gr.Column():
                    cl_company = gr.Textbox(label="Target Company", placeholder="Google India")
                    cl_job_desc = gr.Textbox(label="Job Description", lines=5)
            gen_cl_btn = gr.Button("✨ Generate Cover Letter", variant="primary", size="lg")
            cl_output = gr.Textbox(label="Generated Cover Letter", lines=15, show_copy_button=True)
            gen_cl_btn.click(generate_cover_letter,
                inputs=[cl_name, cl_skills, cl_company, cl_job_desc, cl_achievements],
                outputs=cl_output)

        with gr.TabItem("🌐 Portfolio Bio"):
            with gr.Row():
                bio_name = gr.Textbox(label="Your Name")
                bio_role = gr.Textbox(label="Target Role")
            bio_skills = gr.Textbox(label="Skills", lines=2)
            bio_projects = gr.Textbox(label="Projects", lines=2)
            gen_bio_btn = gr.Button("✨ Generate Bio", variant="primary", size="lg")
            bio_output = gr.Textbox(label="Portfolio Content", lines=15, show_copy_button=True)
            gen_bio_btn.click(generate_bio,
                inputs=[bio_name, bio_skills, bio_projects, bio_role],
                outputs=bio_output)

        with gr.TabItem("📊 Resume Scorer"):
            score_input = gr.Textbox(label="Paste Your Resume Here", lines=15)
            score_btn = gr.Button("🔍 Analyze Resume", variant="primary", size="lg")
            score_output = gr.Textbox(label="Quality Report", lines=12)
            score_btn.click(score_resume_fn, inputs=score_input, outputs=score_output)

    gr.Markdown("---\nBuilt with ❤️ using Google Gemini + Hugging Face")

if __name__ == "__main__":
    demo.launch()
