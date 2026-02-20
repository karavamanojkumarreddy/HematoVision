"""Streamlit application for analyzing civil engineering structures with Gemini Vision."""

from __future__ import annotations

import io
import os
from typing import Optional

import google.generativeai as genai
import streamlit as st
from dotenv import load_dotenv
from PIL import Image, UnidentifiedImageError

# Load environment variables from .env file.
load_dotenv()

SYSTEM_PROMPT = """You are a senior civil structural engineer and construction analyst.

Analyze the provided image of a civil engineering structure.

Provide a structured engineering report with the following sections:

1. Structure Type:
2. Structural Components Identified:
3. Materials Used:
4. Construction Methods Observed:
5. Estimated Dimensions (if visible):
6. Load Bearing Elements:
7. Current Construction Stage:
8. Engineering Observations:
9. Potential Structural Risks:
10. Recommendations:

Be precise, technical, and objective.
Do not hallucinate unknown data.
If unsure, state assumptions clearly."""


def get_model() -> genai.GenerativeModel:
    """Create and return a configured Gemini model instance."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is missing. Add it to your .env file before running the app."
        )

    genai.configure(api_key=api_key)
    return genai.GenerativeModel("gemini-1.5-pro")


def analyze_structure(image: Image.Image, user_prompt: str) -> str:
    """Analyze an uploaded civil engineering image with Gemini and return markdown text."""
    model = get_model()

    # Ensure compatibility with Gemini image processing.
    if image.mode != "RGB":
        image = image.convert("RGB")

    prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        f"User request/context: {user_prompt.strip()}\n\n"
        "Respond using markdown headings and bullet points under each section."
    )

    response = model.generate_content([prompt, image])
    if not response or not getattr(response, "text", None):
        raise RuntimeError("Gemini returned an empty response. Please try again.")

    return response.text.strip()


def load_uploaded_image(uploaded_file) -> Optional[Image.Image]:
    """Safely parse uploaded file into a PIL Image."""
    if uploaded_file is None:
        return None

    try:
        image_bytes = uploaded_file.read()
        return Image.open(io.BytesIO(image_bytes))
    except UnidentifiedImageError as exc:
        raise ValueError("The uploaded file is not a valid image.") from exc


def main() -> None:
    """Render Streamlit UI and handle interactions."""
    st.set_page_config(
        page_title="Civil Engineering Insight Studio",
        page_icon="🏗️",
        layout="wide",
    )

    st.title("Civil Engineering Insight Studio")
    st.caption("Upload an image of a building, bridge, or construction site for engineering analysis.")

    uploaded_file = st.file_uploader(
        "Upload structure image",
        type=["jpg", "jpeg", "png", "webp"],
        help="Supported formats: JPG, JPEG, PNG, WEBP",
    )

    user_prompt = st.text_input(
        "What should the analysis focus on?",
        placeholder="e.g., Evaluate structural risks and likely load-bearing elements.",
    )

    if uploaded_file is not None:
        try:
            preview_image = load_uploaded_image(uploaded_file)
            st.image(preview_image, caption="Uploaded image preview", use_container_width=True)
            # Reset cursor after reading for later operations.
            uploaded_file.seek(0)
        except ValueError as err:
            st.error(str(err))
            return

    if st.button("Analyze", type="primary"):
        if uploaded_file is None:
            st.warning("Please upload an image before starting analysis.")
            return

        if not user_prompt or not user_prompt.strip():
            st.warning("Please provide a request or context for the engineering analysis.")
            return

        try:
            image = load_uploaded_image(uploaded_file)
            if image is None:
                st.warning("Please upload a valid image.")
                return

            with st.spinner("Generating structured engineering report..."):
                report = analyze_structure(image=image, user_prompt=user_prompt)

            st.success("Analysis complete.")
            st.markdown("## Structured Engineering Report")
            st.markdown(report)
        except ValueError as err:
            st.error(f"Input error: {err}")
        except Exception as err:  # Handles API/network/auth errors from Gemini SDK.
            st.error(f"Analysis failed: {err}")


if __name__ == "__main__":
    main()
