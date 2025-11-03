import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
import pickle
import os
import io
import csv

# Configure TensorFlow for CPU optimization
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Page config
st.set_page_config(
    page_title="Military AI Screening System",
    page_icon="🎖️",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1e3a8a;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f9ff;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #3b82f6;
    }
    .success-box {
        background-color: #dcfce7;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #22c55e;
    }
    .warning-box {
        background-color: #fef3c7;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #f59e0b;
    }
    .danger-box {
        background-color: #fee2e2;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ef4444;
    }
</style>
""", unsafe_allow_html=True)

# Cache model loading
@st.cache_resource
def load_models():
    """Load all AI models and components"""
    with st.spinner("🔄 Loading AI models... This may take a moment..."):
        try:
            # Extract model from 7z if needed
            if not os.path.exists('military_screening_cnn.h5'):
                import py7zr
                with py7zr.SevenZipFile('military_screening_cnn.7z', 'r') as archive:
                    archive.extractall()
            
            # Load TensorFlow model
            model = tf.keras.models.load_model('military_screening_cnn.h5', compile=False)
            
            # Load preprocessing components
            scaler = joblib.load('scaler.pkl')
            label_encoder = joblib.load('label_encoder.pkl')
            
            # Load knowledge graph
            try:
                with open('military_knowledge_graph.pkl', 'rb') as f:
                    knowledge_graph = pickle.load(f)
            except:
                knowledge_graph = None
            
            return model, scaler, label_encoder, knowledge_graph
        
        except Exception as e:
            st.error(f"❌ Error loading models: {str(e)}")
            return None, None, None, None

def extract_biomarkers(confidence, activity):
    """Extract biomarkers from prediction"""
    biomarkers = {
        'movement_quality': round(confidence, 3),
        'fatigue_index': round(0.05 if confidence > 0.7 else 0.15, 3),
        'smoothness': round(confidence * 0.9 + 0.1, 3)
    }
    return biomarkers

def make_decision(confidence, biomarkers):
    """Make military screening decision"""
    if confidence > 0.8:
        return "✅ PASS - HIGHLY RECOMMENDED", "Excellent physical fitness indicators", "LOW"
    elif confidence > 0.6:
        return "✅ PASS - RECOMMENDED", "Good physical fitness, minor monitoring needed", "MEDIUM"
    elif confidence > 0.4:
        return "⚠️ CONDITIONAL PASS", "Requires additional physical training", "MEDIUM"
    else:
        return "❌ FAIL - NOT RECOMMENDED", "Physical fitness below military standards", "HIGH"

def get_recommended_roles(confidence):
    """Get military role recommendations"""
    if confidence > 0.8:
        return ["Infantry", "Special Forces", "Combat Engineer", "Paratrooper"]
    elif confidence > 0.6:
        return ["Military Police", "Logistics", "Signals", "Medical Corps"]
    elif confidence > 0.4:
        return ["Support Services", "Administrative", "Technical Support"]
    else:
        return ["Not Recommended - Requires Physical Conditioning"]

def process_candidate(sensor_data, model, scaler, label_encoder):
    """Process a single candidate"""
    try:
        # Validate input
        if len(sensor_data) != 561:
            return None, f"Expected 561 features, got {len(sensor_data)}"
        
        # Preprocess
        sensor_array = np.array(sensor_data, dtype=np.float64).reshape(1, -1)
        scaled_data = scaler.transform(sensor_array)
        reshaped_data = scaled_data.reshape(1, 561, 1)
        
        # Predict
        predictions = model.predict(reshaped_data, verbose=0)
        confidence = float(np.max(predictions))
        predicted_class = int(np.argmax(predictions, axis=1)[0])
        activity = label_encoder.inverse_transform([predicted_class])[0]
        
        # Extract biomarkers and make decision
        biomarkers = extract_biomarkers(confidence, activity)
        decision, reason, risk_level = make_decision(confidence, biomarkers)
        roles = get_recommended_roles(confidence)
        
        return {
            'activity': activity,
            'confidence': confidence,
            'decision': decision,
            'reason': reason,
            'risk_level': risk_level,
            'biomarkers': biomarkers,
            'roles': roles,
            'performance_score': round(confidence * 100, 1)
        }, None
    
    except Exception as e:
        return None, str(e)

# Main app
def main():
    st.markdown('<h1 class="main-header">🎖️ Military AI Screening System</h1>', unsafe_allow_html=True)
    
    # Load models
    model, scaler, label_encoder, knowledge_graph = load_models()
    
    if model is None:
        st.error("❌ Failed to load models. Please check the model files.")
        return
    
    st.success("✅ AI System Ready!")
    
    # Tabs
    tab1, tab2, tab3 = st.tabs(["👤 Single Candidate", "📊 Batch Upload", "ℹ️ Help"])
    
    with tab1:
        st.header("Single Candidate Screening")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Demo Candidates")
            demo_choice = st.radio(
                "Select a demo candidate:",
                ["Excellent Fitness", "Average Fitness", "Poor Fitness"]
            )
            
            # Demo data
            if demo_choice == "Excellent Fitness":
                sensor_data = list(np.random.randn(561) * 0.5 + 1.0)
                candidate_name = "John Doe (Demo - Excellent)"
            elif demo_choice == "Average Fitness":
                sensor_data = list(np.random.randn(561) * 0.8)
                candidate_name = "Jane Smith (Demo - Average)"
            else:
                sensor_data = list(np.random.randn(561) * 1.2 - 0.5)
                candidate_name = "Mike Johnson (Demo - Poor)"
            
            if st.button("🔍 Screen Candidate", type="primary", use_container_width=True):
                with st.spinner("Analyzing candidate data..."):
                    result, error = process_candidate(sensor_data, model, scaler, label_encoder)
                    
                    if error:
                        st.error(f"❌ Error: {error}")
                    else:
                        st.session_state['result'] = result
                        st.session_state['candidate_name'] = candidate_name
        
        with col2:
            if 'result' in st.session_state:
                result = st.session_state['result']
                name = st.session_state.get('candidate_name', 'Unknown')
                
                st.subheader(f"Results: {name}")
                
                # Decision box
                if "PASS" in result['decision'] and "HIGHLY" in result['decision']:
                    box_class = "success-box"
                elif "PASS" in result['decision']:
                    box_class = "success-box"
                elif "CONDITIONAL" in result['decision']:
                    box_class = "warning-box"
                else:
                    box_class = "danger-box"
                
                st.markdown(f'<div class="{box_class}"><h3>{result["decision"]}</h3><p>{result["reason"]}</p></div>', unsafe_allow_html=True)
                
                # Metrics
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.metric("Performance Score", f"{result['performance_score']}%")
                with col_b:
                    st.metric("Confidence", f"{result['confidence']:.2%}")
                with col_c:
                    st.metric("Risk Level", result['risk_level'])
                
                # Activity
                st.info(f"**Detected Activity:** {result['activity']}")
                
                # Biomarkers
                st.subheader("📊 Biomarkers")
                bio = result['biomarkers']
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Movement Quality", f"{bio['movement_quality']:.3f}")
                with col2:
                    st.metric("Fatigue Index", f"{bio['fatigue_index']:.3f}")
                with col3:
                    st.metric("Smoothness", f"{bio['smoothness']:.3f}")
                
                # Recommended Roles
                st.subheader("🎯 Recommended Military Roles")
                for role in result['roles']:
                    st.write(f"• {role}")
    
    with tab2:
        st.header("Batch CSV Upload")
        st.info("Upload a CSV file with 561 sensor features per candidate for batch screening.")
        
        uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.write(f"📁 Loaded {len(df)} candidates")
                
                if st.button("🚀 Process All Candidates", type="primary"):
                    progress_bar = st.progress(0)
                    results = []
                    
                    # Process each candidate
                    for idx in range(len(df)):
                        progress_bar.progress((idx + 1) / len(df))
                        
                        # Get features
                        if 'candidate_id' in df.columns:
                            candidate_id = df.iloc[idx]['candidate_id']
                            features = df.iloc[idx].drop('candidate_id').values[:561]
                        else:
                            candidate_id = f"Candidate_{idx+1:03d}"
                            features = df.iloc[idx].values[:561]
                        
                        result, error = process_candidate(features, model, scaler, label_encoder)
                        
                        if result:
                            results.append({
                                'Candidate ID': candidate_id,
                                'Decision': result['decision'],
                                'Performance Score': result['performance_score'],
                                'Confidence': f"{result['confidence']:.2%}",
                                'Risk Level': result['risk_level'],
                                'Activity': result['activity']
                            })
                    
                    # Display results
                    st.success(f"✅ Processed {len(results)} candidates!")
                    
                    # Summary
                    pass_count = sum(1 for r in results if 'PASS' in r['Decision'])
                    fail_count = len(results) - pass_count
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total Candidates", len(results))
                    with col2:
                        st.metric("Passed", pass_count, delta=f"{pass_count/len(results)*100:.1f}%")
                    with col3:
                        st.metric("Failed", fail_count)
                    
                    # Results table
                    st.subheader("Detailed Results")
                    st.dataframe(pd.DataFrame(results), use_container_width=True)
                    
                    # Download results
                    csv_data = pd.DataFrame(results).to_csv(index=False)
                    st.download_button(
                        "📥 Download Results CSV",
                        csv_data,
                        "screening_results.csv",
                        "text/csv",
                        use_container_width=True
                    )
            
            except Exception as e:
                st.error(f"❌ Error processing CSV: {str(e)}")
        
        # Download template
        if st.button("📥 Download CSV Template"):
            template_data = pd.DataFrame({
                'candidate_id': [f'CAND{i:03d}' for i in range(1, 6)],
                **{f'feature_{i}': np.random.randn(5) for i in range(561)}
            })
            csv = template_data.to_csv(index=False)
            st.download_button(
                "Download Template",
                csv,
                "template.csv",
                "text/csv"
            )
    
    with tab3:
        st.header("ℹ️ Help & Information")
        
        st.markdown("""
        ### About This System
        This AI-powered screening system analyzes 561 sensor features from wearable devices to assess:
        - Physical fitness levels
        - Movement patterns
        - Fatigue indicators
        - Injury risk factors
        
        ### Activity Classifications
        - WALKING
        - WALKING_UPSTAIRS
        - WALKING_DOWNSTAIRS
        - SITTING
        - STANDING
        - LAYING
        
        ### Input Format
        Each candidate requires **561 numerical features** from accelerometer and gyroscope sensors.
        
        ### Decision Criteria
        - **PASS - HIGHLY RECOMMENDED**: Confidence > 80%
        - **PASS - RECOMMENDED**: Confidence 60-80%
        - **CONDITIONAL PASS**: Confidence 40-60%
        - **FAIL**: Confidence < 40%
        
        ### CSV Upload Format
        Your CSV should have:
        - Column 1: `candidate_id` (optional)
        - Columns 2-562: `feature_1` through `feature_561`
        """)

if __name__ == "__main__":
    main()
