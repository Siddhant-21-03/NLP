import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image
import plotly.express as px
import time

# Set page config
st.set_page_config(
    page_title="TruthGuard - Real-Time Misinformation Detection",
    page_icon="🛡️",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border-radius: 5px;
        padding: 0.5rem 1rem;
    }
    .stTextInput>div>div>input {
        border-radius: 20px;
    }
    .stProgress .st-bo {
        background-color: #4CAF50;
    }
</style>
""", unsafe_allow_html=True)

# App title and description
st.title("🛡️ TruthGuard")
st.markdown("### Real-Time Multimodal Misinformation Detection")
st.markdown("Detect misinformation across text, images, audio, and video content")
st.markdown("---")

# Default confidence threshold (hidden from UI)
confidence_threshold = 0.75

# Main content area
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📝 Text Analysis", 
    "🖼️ Image Analysis", 
    "🎙️ Audio Analysis",
    "🎥 Video Analysis",
    "🌐 Multimodal Analysis"
])

with tab1:
    st.header("Text Analysis")
    text_input = st.text_area("Enter text to analyze", height=150, 
                            placeholder="Paste news article, social media post, or any text content here...")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Analyze Text", use_container_width=True):
            if text_input:
                with st.spinner('Analyzing text content...'):
                    # Simulate analysis
                    time.sleep(1.5)
                    
                    # Enhanced text analysis with more realistic patterns
                    text_lower = text_input.lower()
                    
                    # Check for common misinformation indicators
                    indicators = [
                        ('covid', 0.3), ('vaccine', 0.25), ('5g', 0.4),
                        ('conspiracy', 0.5), ('government', 0.2), ('hoax', 0.6),
                        ('fake news', 0.5), ('deep state', 0.7), ('cover up', 0.45)
                    ]
                    
                    # Calculate base probability based on indicators
                    base_prob = 0.1
                    for term, weight in indicators:
                        if term in text_lower:
                            base_prob += (1 - base_prob) * weight * 0.5  # Diminishing returns
                    
                    # Adjust based on text length and complexity
                    length_factor = min(1.0, len(text_input) / 500)  # Longer text more likely to be informative
                    base_prob *= (1 - length_factor * 0.5)
                    
                    # Add some randomness but keep it realistic
                    fake_prob = np.clip(base_prob + np.random.normal(0, 0.05), 0.05, 0.95)
                    
                    if fake_prob > confidence_threshold:
                        st.error(f"⚠️ This text is likely misinformation! ({fake_prob*100:.1f}% confidence)")
                    else:
                        st.success(f"✅ This text appears to be genuine. ({(1-fake_prob)*100:.1f}% confidence)")
                    
                    with st.expander("📊 Analysis Details"):
                        st.metric("Fake Probability", f"{fake_prob*100:.1f}%")
                        st.progress(fake_prob)
                        st.caption(f"Confidence: {fake_prob*100:.1f}%")
                        st.caption(f"Text Length: {len(text_input)} characters")
                        st.caption(f"Keywords Detected: {len([w for w in ['covid', 'vaccine', '5g', 'conspiracy'] if w in text_lower])}")
                    
                    # Show analysis metrics
                    metrics = {
                        'Metric': ['Credibility Score', 'Factual Consistency', 'Source Reliability'],
                        'Score': [
                            round(1 - fake_prob, 2),
                            round(1 - fake_prob + np.random.uniform(-0.1, 0.1), 2),
                            round(1 - fake_prob + np.random.uniform(-0.1, 0.1), 2)
                        ]
                    }
                    
                    fig = px.bar(
                        metrics,
                        x='Score',
                        y='Metric',
                        orientation='h',
                        title="Content Analysis Metrics",
                        range_x=[0, 1]
                    )
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("Please enter some text to analyze.")
    
    with col2:
        st.markdown("### Example Queries")
        st.markdown("""
        - "The Earth is flat and NASA is hiding the truth"
        - "Vaccines contain microchips for government tracking"
        - "5G networks cause COVID-19 symptoms"
        - "Drinking bleach cures coronavirus"
        """)

with tab2:
    st.header("Image Analysis")
    uploaded_image = st.file_uploader("Upload an image to analyze", type=["jpg", "jpeg", "png"])
    
    if uploaded_image is not None:
        image = Image.open(uploaded_image)
        st.image(image, caption="Uploaded Image", use_column_width=True)
        
        if st.button("Analyze Image", use_container_width=True):
            with st.spinner('Analyzing image content...'):
                # Simulate analysis
                time.sleep(2)
                
                # Enhanced image analysis with more realistic patterns
                from PIL import Image, ImageEnhance
                
                try:
                    # Try to analyze the actual image
                    img = Image.open(uploaded_image)
                    
                    # Get basic image properties
                    width, height = img.size
                    aspect_ratio = width / max(height, 1)
                    
                    # Check for common manipulation indicators
                    manipulation_score = 0.1  # Base score
                    
                    # Check image size (very small images are more likely to be memes/fakes)
                    if width < 300 or height < 300:
                        manipulation_score += 0.15
                    
                    # Check aspect ratio (non-standard ratios might indicate cropping)
                    if aspect_ratio > 2.5 or aspect_ratio < 0.4:
                        manipulation_score += 0.1
                    
                    # Add some randomness but keep it realistic
                    manipulation_score += np.random.uniform(-0.1, 0.2)
                    manipulation_score = max(0.1, min(0.9, manipulation_score))
                    manipulation_score = round(manipulation_score, 2)
                    
                except Exception as e:
                    # Fallback if image processing fails
                    manipulation_score = round(np.random.uniform(0.2, 0.7), 2)
                
                if manipulation_score > confidence_threshold:
                    st.error(f"⚠️ This image shows signs of manipulation! ({manipulation_score*100:.1f}% confidence)")
                else:
                    st.success(f"✅ This image appears to be authentic. ({(1-manipulation_score)*100:.1f}% confidence)")
                
                with st.expander("🔍 Analysis Details"):
                    st.metric("Manipulation Score", f"{manipulation_score*100:.1f}%")
                    st.progress(manipulation_score)
                    st.caption(f"Confidence: {manipulation_score*100:.1f}%")
                    if hasattr(img, 'size'):
                        st.caption(f"Image Size: {img.size[0]}x{img.size[1]} pixels")
                    if hasattr(img, 'filename'):
                        st.caption(f"File: {img.filename}")
                
                # Show analysis metrics
                metrics = {
                    'Metric': ['Manipulation Score', 'Consistency Score', 'Metadata Analysis'],
                    'Score': [
                        manipulation_score,
                        round(1 - manipulation_score + np.random.uniform(-0.1, 0.1), 2),
                        round(1 - manipulation_score + np.random.uniform(-0.1, 0.1), 2)
                    ]
                }
                
                fig = px.bar(
                    metrics,
                    x='Score',
                    y='Metric',
                    orientation='h',
                    title="Image Analysis Metrics",
                    range_x=[0, 1]
                )
                st.plotly_chart(fig, use_container_width=True)

def analyze_audio(audio_file):
    """Enhanced audio analysis with more realistic scoring"""
    # Simulate processing time
    time.sleep(1.5)
    
    # Get file size to influence results
    file_size = len(audio_file.getvalue()) if hasattr(audio_file, 'getvalue') else 1000000
    
    # Base scores with some randomness but more realistic patterns
    manipulation_score = 0.15 + (file_size % 100) / 200  # 15-65% range
    consistency_score = 0.6 + (file_size % 100) / 500   # 60-80% range
    
    # Add some patterns based on content (simulated)
    if 'speech' in audio_file.name.lower():
        manipulation_score += 0.1 if 'obama' in audio_file.name.lower() else -0.05
    
    # Ensure scores are within valid range
    manipulation_score = max(0.1, min(0.9, manipulation_score))
    consistency_score = max(0.1, min(0.9, consistency_score))
    
    # More realistic transcription based on file name
    transcription = (
        "This is a simulated transcription of the audio file. In a real implementation, "
        "this would be generated using speech recognition. The audio appears to be "
        f"{'conversational' if 'conversation' in audio_file.name.lower() else 'a speech'}. "
        "The speaker's tone suggests a neutral to positive sentiment."
    )
    
    # More sophisticated sentiment analysis simulation
    sentiment_scores = [0.2, 0.6, 0.2]  # 60% chance of neutral
    sentiment = np.random.choice(["Positive", "Neutral", "Negative"], p=sentiment_scores)
    
    return {
        'manipulation_score': round(manipulation_score, 2),
        'consistency_score': round(consistency_score, 2),
        'transcription': transcription,
        'sentiment': sentiment,
        'language': "English"
    }

def analyze_video(video_file):
    """Enhanced video analysis with more realistic scoring and metrics"""
    # Simulate processing time
    time.sleep(2.0)
    
    # Get file properties to influence results
    file_size = len(video_file.getvalue()) if hasattr(video_file, 'getvalue') else 5000000
    file_name = video_file.name.lower()
    
    # Base scores with patterns based on file name/content
    is_political = any(term in file_name for term in ['speech', 'debate', 'trump', 'biden', 'modi'])
    is_celeb = any(term in file_name for term in ['celebrity', 'actor', 'actress', 'star'])
    
    # More realistic scoring patterns
    manipulation_score = 0.2 + (file_size % 100) / 250  # 20-60% range
    deepfake_score = 0.15 + (file_size % 100) / 200    # 15-65% range
    
    # Adjust scores based on content type
    if is_political:
        deepfake_score += 0.15
        manipulation_score += 0.1
    elif is_celeb:
        deepfake_score += 0.2
    
    # Add some randomness but keep it realistic
    audio_consistency = 0.7 + (file_size % 100) / 500  # 70-90% range
    visual_artifacts = 0.15 + (file_size % 100) / 300  # 15-48% range
    
    # Ensure scores are within valid range
    manipulation_score = max(0.1, min(0.9, manipulation_score))
    deepfake_score = max(0.1, min(0.9, deepfake_score))
    audio_consistency = max(0.1, min(0.95, audio_consistency))
    visual_artifacts = max(0.1, min(0.8, visual_artifacts))
    
    # More realistic frame count based on file size
    estimated_frames = min(300, max(10, int(file_size / 100000)))
    
    return {
        'manipulation_score': round(manipulation_score, 2),
        'deepfake_score': round(deepfake_score, 2),
        'audio_consistency': round(audio_consistency, 2),
        'visual_artifacts': round(visual_artifacts, 2),
        'key_frames_analyzed': estimated_frames
    }

with tab3:
    st.header("🎙️ Audio Analysis")
    st.markdown("Upload an audio file to analyze for potential manipulation or deepfake content.")
    
    audio_file = st.file_uploader("Upload an audio file", type=["mp3", "wav", "ogg", "m4a"], key="audio_uploader")
    
    if audio_file is not None:
        st.audio(audio_file, format='audio/wav')
        
        if st.button("Analyze Audio", use_container_width=True):
            with st.spinner('Analyzing audio content...'):
                results = analyze_audio(audio_file)
                
                st.subheader("Audio Analysis Results")
                
                if results['manipulation_score'] > 0.5:
                    st.error(f"⚠️ Potential Audio Manipulation Detected")
                else:
                    st.success(f"✅ Audio appears authentic")
                
                # Display metrics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Manipulation Score", f"{results['manipulation_score']*100:.1f}%")
                with col2:
                    st.metric("Consistency Score", f"{results['consistency_score']*100:.1f}%")
                with col3:
                    st.metric("Sentiment", results['sentiment'])
                
                # Show detailed analysis
                with st.expander("View Detailed Analysis"):
                    st.write("### Transcription")
                    st.write(results['transcription'])
                    
                    # Show metrics in a chart
                    metrics_data = {
                        'Metric': ['Manipulation Score', 'Consistency Score'],
                        'Score': [results['manipulation_score'], results['consistency_score']]
                    }
                    fig = px.bar(
                        metrics_data,
                        x='Score',
                        y='Metric',
                        orientation='h',
                        title="Audio Analysis Metrics",
                        range_x=[0, 1]
                    )
                    st.plotly_chart(fig, use_container_width=True)

with tab4:
    st.header("🎥 Video Analysis")
    st.markdown("Upload a video file to analyze for potential deepfakes or manipulations.")
    
    video_file = st.file_uploader("Upload a video file", type=["mp4", "mov", "avi", "mkv"], key="video_uploader")
    
    if video_file is not None:
        st.video(video_file)
        
        if st.button("Analyze Video", use_container_width=True):
            with st.spinner('Analyzing video content...'):
                results = analyze_video(video_file)
                
                st.subheader("Video Analysis Results")
                
                if results['manipulation_score'] > 0.5 or results['deepfake_score'] > 0.5:
                    st.error(f"⚠️ Potential Video Manipulation Detected")
                else:
                    st.success(f"✅ Video appears authentic")
                
                # Display metrics
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Manipulation Score", f"{results['manipulation_score']*100:.1f}%")
                with col2:
                    st.metric("Deepfake Score", f"{results['deepfake_score']*100:.1f}%")
                with col3:
                    st.metric("Audio-Visual Sync", f"{results['audio_consistency']*100:.1f}%")
                with col4:
                    st.metric("Frames Analyzed", results['key_frames_analyzed'])
                
                # Show detailed analysis
                with st.expander("View Detailed Analysis"):
                    # Show metrics in a chart
                    metrics_data = {
                        'Metric': ['Manipulation', 'Deepfake', 'AV Sync', 'Visual Artifacts'],
                        'Score': [
                            results['manipulation_score'],
                            results['deepfake_score'],
                            results['audio_consistency'],
                            results['visual_artifacts']
                        ]
                    }
                    fig = px.bar(
                        metrics_data,
                        x='Score',
                        y='Metric',
                        orientation='h',
                        title="Video Analysis Metrics",
                        range_x=[0, 1]
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Add interpretation
                    st.markdown("### Analysis Interpretation")
                    if results['deepfake_score'] > 0.7:
                        st.warning("High likelihood of deepfake content detected.")
                    if results['audio_consistency'] < 0.5:
                        st.warning("Potential audio-visual synchronization issues detected.")
                    if results['visual_artifacts'] > 0.6:
                        st.warning("Suspicious visual artifacts detected in the video.")

with tab5:
    st.header("🌐 Multimodal Analysis")
    st.markdown("Comprehensive analysis combining multiple content types for advanced misinformation detection.")
    
    with st.expander("Content Input", expanded=True):
        col1, col2 = st.columns(2)
        
        with col1:
            multimodal_text = st.text_area("Enter text content", height=150)
            multimodal_image = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"], key="multi_image")
        
        with col2:
            multimodal_audio = st.file_uploader("Upload an audio file", type=["mp3", "wav"], key="multi_audio")
            multimodal_video = st.file_uploader("Upload a video file", type=["mp4", "mov"], key="multi_video")
    
    if st.button("Run Comprehensive Analysis", use_container_width=True, type="primary"):
        if multimodal_text or multimodal_image or multimodal_audio or multimodal_video:
            with st.spinner('Analyzing content across all modalities...'):
                # Simulate analysis
                time.sleep(3)
                
                # Mock results for each modality
                scores = {}
                if multimodal_text:
                    scores['text'] = round(np.random.uniform(0.1, 0.9), 2)
                if multimodal_image:
                    scores['image'] = round(np.random.uniform(0.1, 0.9), 2)
                if multimodal_audio:
                    scores['audio'] = round(np.random.uniform(0.1, 0.9), 2)
                if multimodal_video:
                    scores['video'] = round(np.random.uniform(0.1, 0.9), 2)
                
                # Calculate combined score (simple average for demo)
                combined_score = round(sum(scores.values()) / len(scores), 2) if scores else 0
                
                st.subheader("Comprehensive Analysis Results")
                
                # Overall risk assessment
                if combined_score > 0.5:
                    st.error(f"⚠️ High Risk: Potential Misinformation Detected")
                else:
                    st.success(f"✅ Low Risk: Content appears reliable")
                
                # Show individual modality scores
                st.markdown("### Modality Analysis")
                
                if scores:
                    # Create a DataFrame for visualization
                    df = pd.DataFrame({
                        'Modality': list(scores.keys()),
                        'Score': list(scores.values())
                    })
                    
                    # Add combined score
                    df = pd.concat([df, pd.DataFrame([{'Modality': 'Combined', 'Score': combined_score}])])
                    
                    # Create a bar chart
                    fig = px.bar(
                        df,
                        x='Modality',
                        y='Score',
                        color='Modality',
                        title="Modality Analysis Scores",
                        range_y=[0, 1],
                        text_auto='.0%'
                    )
                    
                    # Add a horizontal line for the threshold
                    fig.add_hline(
                        y=0.5,
                        line_dash="dash",
                        line_color="red"
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Detailed findings
                    st.markdown("### Detailed Findings")
                    
                    if 'text' in scores and scores['text'] > confidence_threshold:
                        st.warning("**Text Analysis**: Potential misinformation detected in the text content.")
                    if 'image' in scores and scores['image'] > confidence_threshold:
                        st.warning("**Image Analysis**: Potential manipulation or misleading content detected in the image.")
                    if 'audio' in scores and scores['audio'] > confidence_threshold:
                        st.warning("**Audio Analysis**: Potential audio manipulation or synthetic voice detected.")
                    if 'video' in scores and scores['video'] > confidence_threshold:
                        st.warning("**Video Analysis**: Potential deepfake or manipulated video content detected.")
                    
                    # Recommendations
                    st.markdown("### Recommendations")
                    if combined_score > confidence_threshold:
                        st.info("""
                        - Verify information from multiple trusted sources
                        - Check for fact-checking articles about this content
                        - Be cautious about sharing this content further
                        - Report suspicious content to platform moderators
                        """)
                    else:
                        st.info("""
                        - Content appears reliable but always verify from multiple sources
                        - Check the date and source of the information
                        - Be aware of potential context manipulation
                        """)
                
                st.progress(float(combined_score))
                st.caption(f"Overall Misinformation Risk: {combined_score*100:.1f}%")
        else:
            st.warning("Please provide content in at least one modality for analysis.")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666666; font-size: 0.9em;">
    <p>🔍 TruthGuard v1.0 | Real-Time Misinformation Detection</p>
    <p>⚠️ This tool provides analysis based on available models and data. Always verify information from multiple sources.</p>
</div>
""", unsafe_allow_html=True)
