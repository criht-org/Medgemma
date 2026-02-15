import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import os
from pypdf import PdfReader
from PIL import Image
import io

# Branding and Page Config
st.set_page_config(page_title="INNOVDOC -by-doc-for-doc", page_icon="🩺", layout="wide")

# Custom CSS for Premium Look
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    .stChatFloatingInputContainer {
        bottom: 20px;
    }
    .medical-header {
        color: #2c3e50;
        font-family: 'Inter', sans-serif;
        font-weight: 700;
        font-size: 2.5rem;
        margin-bottom: 0.5rem;
    }
    .doctor-credit {
        color: #7f8c8d;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# Branding Sidebar
with st.sidebar:
    st.markdown("<h1 style='color: #2e86de;'>INNOVDOC</h1>", unsafe_allow_html=True)
    st.markdown("<p style='font-style: italic;'>by Dr. R. K. Ramanan</p>", unsafe_allow_html=True)
    st.divider()
    
    st.header("Settings")
    hf_token = st.text_input("Hugging Face Token", type="password", value=os.getenv("HF_TOKEN", ""))
    model_choice = st.selectbox(
        "Select Model", 
        [
            "google/medgemma-1.5-4b-it", 
            "google/medgemma-4b-it", 
            "google/medgemma-27b-it"
        ],
        help="MedGemma 1.5 supports multimodal analysis (images + text)."
    )
    
    st.divider()
    st.header("Medical Files")
    uploaded_file = st.file_uploader("Upload Case File (PDF, Image, Text)", type=["pdf", "png", "jpg", "jpeg", "txt"])

# Persistent State
if "messages" not in st.session_state:
    st.session_state.messages = []

# Model/Processor Loading Logic (Cached)
@st.cache_resource
def load_model_and_processor(model_name, token):
    if not token:
        return None, None, None
    try:
        from transformers import AutoProcessor
        
        tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)
        
        # Load processor for multimodal support if available
        try:
            processor = AutoProcessor.from_pretrained(model_name, token=token)
        except:
            processor = None
            
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
            token=token
        )
        return tokenizer, processor, model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None

# Main UI
st.markdown("<div class='medical-header'>INNOVDOC</div>", unsafe_allow_html=True)
st.markdown("<div class='doctor-credit'>Powered by MedGemma | Developed by Dr. R. K. Ramanan</div>", unsafe_allow_html=True)

# Handle File Content
context = ""
image_data = None
if uploaded_file:
    if uploaded_file.type == "application/pdf":
        reader = PdfReader(uploaded_file)
        for page in reader.pages:
            context += page.extract_text() + "\n"
        st.success("PDF Context Loaded!")
    elif uploaded_file.type.startswith("image/"):
        image_data = Image.open(uploaded_file).convert("RGB")
        st.image(image_data, caption="Uploaded Medical Image", use_container_width=True)
        st.success("Medical Image Loaded! (Use MedGemma 1.5 for analysis)")
    else:
        context = uploaded_file.read().decode("utf-8")
        st.success("Text File Context Loaded!")

# Chat Interface
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("How can I help with your clinical query today?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    if not hf_token:
        st.warning("Please provide your Hugging Face token in the sidebar to start.")
    else:
        tokenizer, processor, model = load_model_and_processor(model_choice, hf_token)
        
        if model:
            with st.chat_message("assistant"):
                with st.spinner("Analyzing..."):
                    # Prepare prompt with context if available
                    full_prompt = f"Context: {context}\n\nUser Question: {prompt}" if context else prompt
                    
                    # For multimodal models
                    if image_data and processor:
                        # Correct prompt format for multimodal Gemma3/MedGemma
                        # Usually it's <image>\nPrompt
                        messages = [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image"},
                                    {"type": "text", "text": full_prompt},
                                ],
                            }
                        ]
                        input_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
                        inputs = processor(text=input_text, images=image_data, return_tensors="pt")
                    else:
                        input_text = f"<start_of_turn>user\n{full_prompt}<end_of_turn>\n<start_of_turn>model\n"
                        inputs = tokenizer(input_text, return_tensors="pt")
                    
                    if torch.cuda.is_available():
                        inputs = {k: v.to("cuda") for k, v in inputs.items()}
                    
                    # Generate response
                    outputs = model.generate(
                        **inputs, 
                        max_new_tokens=512, 
                        temperature=0.7, 
                        do_sample=True
                    )
                    
                    # Decoding logic varies for multimodal
                    if processor and image_data:
                        # Processor decoding usually handles the whole batch
                        response = processor.batch_decode(outputs, skip_special_tokens=True)[0]
                        # Remove the input prompt part
                        if "model" in response:
                            response = response.split("model")[-1].strip()
                    else:
                        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
                        response = response.split("<start_of_turn>model\n")[-1]
                    
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                    
                    # Visualization of Bounding Boxes (Visual Grounding)
                    import re
                    from PIL import ImageDraw
                    
                    # Look for [y0, x0, y1, x1] or similar patterns in JSON/Text
                    bbox_pattern = r'\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]'
                    matches = re.finditer(bbox_pattern, response)
                    found_bboxes = list(matches)
                    
                    if found_bboxes and image_data:
                        st.info("🎯 Medical Localization Detected! Drawing bounding boxes...")
                        
                        # Create a copy to draw on
                        draw_img = image_data.copy()
                        draw = ImageDraw.Draw(draw_img)
                        width, height = draw_img.size
                        
                        for match in found_bboxes:
                            try:
                                # MedGemma uses [y0, x0, y1, x1] normalized to 1000
                                y0, x0, y1, x1 = map(int, match.groups())
                                
                                # Convert normalized 1000-scale to actual pixel coordinates
                                left = x0 * width / 1000
                                top = y0 * height / 1000
                                right = x1 * width / 1000
                                bottom = y1 * height / 1000
                                
                                # Draw the box
                                draw.rectangle([left, top, right, bottom], outline="#e74c3c", width=5)
                                # Label (if we can find one nearby, or just Generic)
                                draw.text((left + 5, top + 5), "ABNORMALITY", fill="#e74c3c")
                            except:
                                continue
                        
                        st.image(draw_img, caption="Grounded Medical Analysis", use_container_width=True)
                        st.success("Anatomical regions highlighted based on model findings.")
        else:
            st.error("Model could not be initialized. Check your token and permissions.")


# Footer info
st.divider()
st.caption("Disclaimer: This tool is for research purposes and should not be used as a substitute for professional medical advice.")
