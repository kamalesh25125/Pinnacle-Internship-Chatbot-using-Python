import streamlit as st
import random
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================
# KNOWLEDGE BASE
# ==========================

knowledge = """
Python is a popular programming language used for web development, data science, artificial intelligence, and automation.
Artificial Intelligence is the simulation of human intelligence by machines.
Machine Learning is a subset of Artificial Intelligence that allows systems to learn from data.
Deep Learning is a subset of Machine Learning that uses neural networks.
Data Science involves collecting, processing, and analyzing data to extract useful insights.
Streamlit is a Python framework used to build interactive web applications.
Chatbots are software applications that simulate conversations with users.
HTML is used to structure web pages.
CSS is used to style web pages.
JavaScript is used to make web pages interactive.
SQL is a language used to manage databases.
Git is a version control system used by developers.
GitHub is a platform used to host and share code repositories.
Cloud Computing allows users to access computing resources over the internet.
Amazon Web Services AWS is a popular cloud platform.
Microsoft Azure is a cloud computing platform provided by Microsoft.
Cybersecurity is the practice of protecting systems and data from attacks.
KL University is a private university located in Hyderabad India.
Computer Science is the study of computers algorithms and software systems.
An algorithm is a step-by-step procedure used to solve a problem.
"""

sentences = [s.strip() for s in knowledge.split(".") if s.strip()]

# ==========================
# PAGE SETUP
# ==========================

st.set_page_config(
    page_title="Smart Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 Smart AI Chatbot")
st.caption("Python + NLP + Memory")

# ==========================
# SESSION STATE
# ==========================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "memory" not in st.session_state:
    st.session_state.memory = {}

user_memory = st.session_state.memory

# ==========================
# CHATBOT LOGIC
# ==========================

def get_response(user_input):

    msg = user_input.lower()

    # Greetings
    if any(word in msg for word in ["hi", "hello", "hey"]):
        return random.choice([
            "Hey! How's your day going?",
            "Hello! Nice to see you.",
            "Hi there! What would you like to talk about?",
            "Hey! I'm doing great. How about you?"
        ])

    # Name Memory
    if "my name is" in msg:

        try:
            name = user_input.split("is", 1)[1].strip().title()
            user_memory["name"] = name
            return f"Nice to meet you, {name}! 😊"
        except:
            return "I didn't catch your name."

    if "what is my name" in msg:

        if "name" in user_memory:
            return f"Your name is {user_memory['name']}."
        else:
            return "You haven't told me your name yet."

    # How are you
    if "how are you" in msg:
        return random.choice([
            "I'm doing great! Thanks for asking.",
            "Pretty good! Ready to help.",
            "All systems are running smoothly 😄"
        ])

    # Mood Detection
    if any(word in msg for word in ["sad", "upset", "depressed"]):
        return random.choice([
            "I'm sorry you're feeling that way. Want to talk about it?",
            "Bad days happen. Tomorrow can be better.",
            "I'm here to listen."
        ])

    if any(word in msg for word in ["happy", "excited"]):
        return random.choice([
            "That's awesome to hear!",
            "I'm glad you're having a good day.",
            "Keep that positive energy going!"
        ])

    # Jokes
    if "joke" in msg:
        return random.choice([
            "Why do programmers hate nature? Too many bugs.",
            "Why was the computer cold? It left its Windows open.",
            "Why do Java developers wear glasses? Because they don't C#."
        ])

    # Motivation
    if any(word in msg for word in ["motivate", "motivation"]):
        return random.choice([
            "Success comes from consistency, not perfection.",
            "Every expert was once a beginner.",
            "Keep going. Small progress is still progress.",
            "Discipline beats motivation."
        ])

    # Time
    if "time" in msg:
        return f"The current time is {datetime.now().strftime('%I:%M %p')}"

    # Date
    if "date" in msg:
        return f"Today's date is {datetime.now().strftime('%d-%m-%Y')}"

    # Programming
    if "python" in msg:
        return "Python is widely used in AI, Data Science, Web Development, and Automation."

    if "java" in msg:
        return "Java is a powerful object-oriented language used in enterprise applications."

    if "c++" in msg:
        return "C++ is popular in game development, operating systems, and competitive programming."

    if "ai" in msg:
        return "Artificial Intelligence enables machines to learn, reason, and solve problems."

    # Goodbye
    if any(word in msg for word in ["bye", "goodbye"]):
        return "Goodbye! Have a wonderful day. 👋"

    # ==========================
    # TF-IDF KNOWLEDGE SEARCH
    # ==========================

    all_sentences = sentences + [user_input]

    vectorizer = TfidfVectorizer()

    tfidf_matrix = vectorizer.fit_transform(all_sentences)

    similarity = cosine_similarity(
        tfidf_matrix[-1],
        tfidf_matrix[:-1]
    )

    idx = similarity.argmax()

    score = similarity[0][idx]

    if score > 0.15:
        return sentences[idx]

    # ==========================
    # HUMAN FALLBACK
    # ==========================

    return random.choice([
        "That's interesting. Tell me more.",
        "I see. What makes you think that?",
        "Could you explain that a little more?",
        "Hmm, that's worth discussing.",
        "I'm listening.",
        "That's an interesting perspective.",
        "Can you elaborate on that?",
        "What do you think about it?",
        "That sounds fascinating.",
        "I'd love to hear more about that."
    ])

# ==========================
# DISPLAY CHAT
# ==========================

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# ==========================
# USER INPUT
# ==========================

user_input = st.chat_input("Type your message...")

if user_input:

    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    response = get_response(user_input)

    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })

    st.rerun()