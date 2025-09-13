import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import streamlit as st
import speech_recognition as sr
import webbrowser

# Load dataset
df = pd.read_csv("disease.csv")
X = df.drop("disease", axis=1)
y = df["disease"]

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Voice input function
def voice_input():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        st.info("🎤 Speak your symptoms clearly...")
        try:
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=7)
            text = recognizer.recognize_google(audio)
            st.success(f"You said: {text}")
            return text
        except sr.UnknownValueError:
            st.error("Sorry, could not understand audio.")
            return ""
        except sr.RequestError:
            st.error("Speech recognition service unavailable.")
            return ""

# Streamlit UI
st.title("🏥 HealthMate – AI Symptom Checker")
st.write("Select your symptoms or use voice input, then click Predict.")

# Tagline section
st.markdown("## 🌿 Healthcare & Wellness: *AI in diagnostics, patient care, and mental health*")

# --- Add these columns for extra features ---
col1, col2, col3 = st.columns(3)
with col1:
     if st.button("📱 Mobile App (Coming Soon)"):
        webbrowser.open_new_tab(
            "https://www.google.com/search?q=near+by+hospital+list+in+tiptur+karnataka&sca_esv=d2b59b7238d5f6ec&sxsrf=AE3TifMVHClsVBvn3fZqOA4b1jzkDDL1UQ:1757401180242&udm=50&fbs=AIIjpHxU7SXXniUZfeShr2fp4giZMLQ4RPdPjLPmOakFCN7X8DoRw1EZlSAGGls2cTYF6YJS1tDy0u3q87Y4hRUN2kH-d0ZE9kwZshfJAEq71srCUjnaiL1BYZ-pYiLnD3ezPc7Q28nADg8Nl-INey9lzzvV3pZKppQASBVbHpFZ7SEJdNANha57xNzZj3F5bvVppHTS2HAX9QpcRiS-WKRWw3rz9RVrwQ&aep=1&ntc=1&sa=X&ved=2ahUKEwil4c3IjcuPAxWGRmwGHfnJHa4Q2J8OegQIEBAD&biw=1536&bih=730&dpr=1.25"
        )
with col2:
    st.button("🏥 Hospital Integration (Prototype)")
with col3:
    st.button("👨‍⚕ Live Doctor Consultation (Future)")

st.write("---")  # divider


# Symptom checkboxes
symptoms = list(X.columns)
user_input = [st.checkbox(symptom) for symptom in symptoms]
user_input = [1 if val else 0 for val in user_input]

# Voice input button
if st.button("🎤 Speak Symptoms"):
    spoken_text = voice_input()
    if spoken_text:
        # Convert spoken text into binary input vector
        user_input = [1 if symptom.lower() in spoken_text.lower() else 0 for symptom in symptoms]

# Prediction button
if st.button("Predict"):
    prediction = model.predict([user_input])[0]
    st.success(f"🤖 Our AI suggests: *{prediction}*")

    # Precaution messages
    precaution = {
        "COVID-19": "Isolate, wear mask, consult doctor if severe, take paracetamol.",
        "Common Cold": "Stay hydrated, rest well, steam inhalation.",
        "Flu": "Rest, drink fluids, consult doctor if symptoms worsen.",
        "Dengue": "Seek immediate medical care, avoid self-medication, drink fluids.",
        "Migraine": "Rest in dark room, avoid triggers, consult neurologist.",
        "Food Poisoning": "Drink ORS, rest, avoid oily food, consult doctor if severe.",
        "Diarrhea": "Stay hydrated, drink ORS, avoid outside food.",
        "Stress": "Meditation, exercise, deep breathing, sleep well.",
        "Bronchitis": "Avoid smoke/dust, take steam, consult doctor if chronic.",
        "Asthma": "Use inhaler, avoid dust/allergens, consult doctor.",
        "Pneumonia": "Seek medical attention, antibiotics if prescribed.",
        "Depression": "Talk to friends/family, counseling, consult psychologist.",
        "Anemia": "Eat iron-rich foods, take supplements if prescribed.",
        "Ulcer": "Avoid spicy foods, consult doctor, take prescribed medicines.",
        "Malaria": "Seek medical help, take antimalarial drugs, sleep under nets."
    }
    st.info(precaution.get(prediction, "Consult a doctor for more details."))
