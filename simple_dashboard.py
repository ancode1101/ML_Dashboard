import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
import io
import warnings
import hashlib
import time
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="Advanced ML Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Authentication functions
def hash_password(password):
    """Hash password using SHA-256"""
    return hashlib.sha256(password.encode()).hexdigest()

def check_credentials(username, password):
    """Check if credentials are valid"""
    # Simple hardcoded users for demo (in production, use a database)
    users = {
        "admin": hash_password("admin123"),
        "user": hash_password("user123"),
        "demo": hash_password("demo123")
    }
    return users.get(username) == hash_password(password)

def init_session_state():
    """Initialize session state variables"""
    if 'authenticated' not in st.session_state:
        st.session_state.authenticated = False
    if 'username' not in st.session_state:
        st.session_state.username = None
    if 'login_attempts' not in st.session_state:
        st.session_state.login_attempts = 0
    if 'last_attempt' not in st.session_state:
        st.session_state.last_attempt = 0
    if 'session_restored' not in st.session_state:
        st.session_state.session_restored = False

def show_profile_section():
    """Display profile section in top right corner"""
    # Create a fixed position container for the profile section
    if st.session_state.authenticated:
        # Profile dropdown for authenticated users
        with st.container():
            st.markdown('<div class="profile-container">', unsafe_allow_html=True)
            with st.popover("👤 Profile", use_container_width=False):
                st.markdown(f"**👤 {st.session_state.username}**")
                st.markdown(f"*Role: Data Analyst*")
                st.markdown("---")
                
                # User info section
                st.markdown("**📊 Dashboard Features:**")
                st.markdown("• Advanced Visualizations")
                st.markdown("• Machine Learning Models")
                st.markdown("• Data Analysis Tools")
                st.markdown("---")
                
                # Logout button
                if st.button("🚪 Logout", key="logout_btn", type="secondary", use_container_width=True):
                    st.session_state.authenticated = False
                    st.session_state.username = None
                    
                    # Clear session from localStorage
                    st.markdown('''
                    <script>
                    clearSession();
                    </script>
                    ''', unsafe_allow_html=True)
                    
                    st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)
    else:
        # Login dropdown for non-authenticated users
        with st.container():
            st.markdown('<div class="profile-container">', unsafe_allow_html=True)
            with st.popover("🔐 Login", use_container_width=False):
                st.markdown("**🔐 Sign In**")
                st.markdown("---")
                
                with st.form("profile_login_form"):
                    username = st.text_input("Username", placeholder="Enter username", key="profile_username")
                    password = st.text_input("Password", type="password", placeholder="Enter password", key="profile_password")
                    submit_button = st.form_submit_button("Login", type="primary", use_container_width=True)
                    
                    if submit_button:
                        current_time = time.time()
                        
                        # Rate limiting: max 3 attempts per minute
                        if (current_time - st.session_state.last_attempt) < 60:
                            if st.session_state.login_attempts >= 3:
                                st.error("Too many login attempts. Please wait 1 minute.")
                            else:
                                if username and password:
                                    if check_credentials(username, password):
                                        st.session_state.authenticated = True
                                        st.session_state.username = username
                                        st.session_state.login_attempts = 0
                                        
                                        # Save session to localStorage
                                        st.markdown(f'''
                                        <script>
                                        saveSession('{username}', true);
                                        </script>
                                        ''', unsafe_allow_html=True)
                                        
                                        st.success(f"Welcome, {username}!")
                                        st.rerun()
                                    else:
                                        st.session_state.login_attempts += 1
                                        st.session_state.last_attempt = current_time
                                        st.error("Invalid username or password")
                                else:
                                    st.error("Please enter both username and password")
                        else:
                            st.session_state.login_attempts = 0
                            if username and password:
                                if check_credentials(username, password):
                                    st.session_state.authenticated = True
                                    st.session_state.username = username
                                    st.session_state.login_attempts = 0
                                    
                                    # Save session to localStorage
                                    st.markdown(f'''
                                    <script>
                                    saveSession('{username}', true);
                                    </script>
                                    ''', unsafe_allow_html=True)
                                    
                                    st.success(f"Welcome, {username}!")
                                    st.rerun()
                                else:
                                    st.session_state.login_attempts += 1
                                    st.session_state.last_attempt = current_time
                                    st.error("Invalid username or password")
                            else:
                                st.error("Please enter both username and password")
                
                # Demo credentials info
                st.markdown("**Demo Credentials:**")
                st.markdown("- Username: `admin` | Password: `admin123`")
                st.markdown("- Username: `user` | Password: `user123`")
                st.markdown("- Username: `demo` | Password: `demo123`")
            st.markdown('</div>', unsafe_allow_html=True)
    
    # Welcome message at the top (only for authenticated users)
    if st.session_state.authenticated:
        st.markdown(f'''
        <div class="welcome-board">
            <h3 style="color: #4facfe; margin: 0; font-size: 1.5rem;">🎉 Welcome to the Advanced ML Dashboard, {st.session_state.username}!</h3>
            <p style="color: #a0a0a0; margin: 10px 0 0 0; font-size: 1rem;">Explore your data with powerful visualizations and machine learning models</p>
        </div>
        ''', unsafe_allow_html=True)

# Profile section positioning CSS
st.markdown("""
<style>
    /* Profile section container positioning */
    .profile-container {
        position: fixed !important;
        top: 10px !important;
        right: 10px !important;
        z-index: 10000 !important;
        background: rgba(26, 26, 46, 0.9) !important;
        border: 1px solid rgba(255, 255, 255, 0.2) !important;
        border-radius: 20px !important;
        backdrop-filter: blur(10px) !important;
        padding: 8px 12px !important;
    }

    /* Profile button styling */
    .profile-container button {
        background: transparent !important;
        border: none !important;
        color: white !important;
        font-size: 14px !important;
        padding: 4px 8px !important;
        border-radius: 15px !important;
    }

    /* Popover dropdown placement */
    .stPopover > div[data-baseweb="popover"] {
        position: fixed !important;
        top: 60px !important;
        right: 20px !important;
        left: auto !important;
        transform: none !important;
        z-index: 9999 !important;
    }

    /* Adjust main content spacing */
    .main .block-container {
        padding-top: 60px !important;
    }

    /* Welcome board spacing */
    .welcome-board {
        margin-top: 60px !important;
    }
</style>
""", unsafe_allow_html=True)

def main():
    # Initialize session state
    init_session_state()
    
    # Remove default header
    st.markdown('<style>header {visibility: hidden;}</style>', unsafe_allow_html=True)
    
    # Show profile section (handles both login and profile) - ALWAYS VISIBLE
    show_profile_section()
    
    # Add localStorage JavaScript for session persistence
    st.markdown('''
    <script>
    // localStorage functions for session persistence
    function saveSession(username, authenticated) {
        localStorage.setItem('ml_dashboard_username', username);
        localStorage.setItem('ml_dashboard_authenticated', authenticated);
        localStorage.setItem('ml_dashboard_timestamp', Date.now());
    }
    
    function getSession() {
        const username = localStorage.getItem('ml_dashboard_username');
        const authenticated = localStorage.getItem('ml_dashboard_authenticated') === 'true';
        const timestamp = localStorage.getItem('ml_dashboard_timestamp');
        
        // Check if session is less than 24 hours old
        if (timestamp && (Date.now() - parseInt(timestamp)) < 24 * 60 * 60 * 1000) {
            return { username, authenticated };
        } else {
            // Clear expired session
            clearSession();
            return { username: null, authenticated: false };
        }
    }
    
    function clearSession() {
        localStorage.removeItem('ml_dashboard_username');
        localStorage.removeItem('ml_dashboard_authenticated');
        localStorage.removeItem('ml_dashboard_timestamp');
    }
    </script>
    ''', unsafe_allow_html=True)
    
    # Simple welcome message
    if st.session_state.authenticated:
        st.markdown(f'''
        <div style="text-align: center; margin-top: 100px;">
            <h1 style="color: #4facfe;">🎉 Welcome, {st.session_state.username}!</h1>
            <p style="color: #a0a0a0;">You are successfully logged in to the ML Dashboard</p>
        </div>
        ''', unsafe_allow_html=True)
    else:
        st.markdown('''
        <div style="text-align: center; margin-top: 100px;">
            <h1 style="color: #4facfe;">🔐 ML Dashboard</h1>
            <p style="color: #a0a0a0;">Please login using the button in the top right corner</p>
        </div>
        ''', unsafe_allow_html=True)

if __name__ == "__main__":
    main()
