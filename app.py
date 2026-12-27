
import streamlit as st
import pandas as pd
import joblib

# --------------------------------
# 1. LOAD MODEL
# --------------------------------

@st.cache_resource
def load_model():
    return joblib.load("models/examguard_model.pkl")

examguard = load_model()

model = examguard["model"]
preprocessor = examguard["preprocessor"]
features = examguard["features"]


# --------------------------------
# 2. PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="ExamGuard",
    page_icon="🛡️",
    layout="wide"
)


# --------------------------------
# 3. SIDEBAR NAVIGATION
# --------------------------------

with st.sidebar:
    st.title("🛡️ ExamGuard")
    st.caption("AI-Powered Exam Monitoring")

    st.divider()

    page = st.radio(
        "Navigation",
        ["Dashboard", "About Project"],
        key="main_navigation"
    )

    st.divider()

    st.caption("Machine Learning Project")
    st.caption("Random Forest Classifier")


# --------------------------------
# 4. DASHBOARD PAGE
# --------------------------------

if page == "Dashboard":

    st.title("🛡️ ExamGuard Dashboard")

    st.markdown(
        "### Suspicious Behaviour Detection System"
    )

    st.write(
        "An ML-powered decision-support prototype "
        "for identifying potentially suspicious exam behaviour."
    )

    st.info(
        "Predictions are intended for human review. "
        "They do not prove cheating."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric("ML Algorithm", "Random Forest")
    col2.metric("Input Features", "31")
    col3.metric("Encoded Features", "40")

    st.divider()

    st.header("Behaviour Analysis")

    st.write("Enter the exam-related behavioural details below.")

    # --------------------------------
    # 5. INPUT FORM
    # --------------------------------

    with st.form("exam_form"):

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Face & Head Details")

            no_of_face = st.number_input(
                "Number of Faces", 0, 10, 1
            )

            face_x = st.number_input("Face X", value=0.0)
            face_y = st.number_input("Face Y", value=0.0)
            face_w = st.number_input("Face Width", value=0.0)
            face_h = st.number_input("Face Height", value=0.0)

            face_conf = st.slider(
                "Face Confidence", 0.0, 1.0, 0.9
            )

            head_pose = st.selectbox(
                "Head Pose",
                ["forward", "left", "right", "down", "Unknown"]
            )

            head_pitch = st.number_input("Head Pitch", value=0.0)
            head_yaw = st.number_input("Head Yaw", value=0.0)
            head_roll = st.number_input("Head Roll", value=0.0)

            st.subheader("Hand Details")

            hand_count = st.number_input(
                "Hand Count", 0, 10, 2
            )

            left_hand_x = st.number_input("Left Hand X", value=0.0)
            left_hand_y = st.number_input("Left Hand Y", value=0.0)
            right_hand_x = st.number_input("Right Hand X", value=0.0)
            right_hand_y = st.number_input("Right Hand Y", value=0.0)

        with col2:

            st.subheader("Eye & Gaze Details")

            left_eye_x = st.number_input("Left Eye X", value=0.0)
            left_eye_y = st.number_input("Left Eye Y", value=0.0)

            right_eye_x = st.number_input("Right Eye X", value=0.0)
            right_eye_y = st.number_input("Right Eye Y", value=0.0)

            nose_tip_x = st.number_input("Nose Tip X", value=0.0)
            nose_tip_y = st.number_input("Nose Tip Y", value=0.0)

            mouth_x = st.number_input("Mouth X", value=0.0)
            mouth_y = st.number_input("Mouth Y", value=0.0)

            gaze_on_script = st.selectbox(
                "Gaze on Script", [1, 0]
            )

            gaze_direction = st.selectbox(
                "Gaze Direction",
                [
                    "center",
                    "bottom_left",
                    "bottom_right",
                    "top_left",
                    "top_right",
                    "Unknown"
                ]
            )

            gazePoint_x = st.number_input("Gaze Point X", value=0.0)
            gazePoint_y = st.number_input("Gaze Point Y", value=0.0)

            pupil_left_x = st.number_input("Left Pupil X", value=0.0)
            pupil_left_y = st.number_input("Left Pupil Y", value=0.0)

            pupil_right_x = st.number_input("Right Pupil X", value=0.0)
            pupil_right_y = st.number_input("Right Pupil Y", value=0.0)

        submit = st.form_submit_button(
            "🔍 Analyze Behaviour",
            use_container_width=True
        )

    # --------------------------------
    # 6. MODEL PREDICTION
    # --------------------------------

    if submit:

        input_data = {
            "no_of_face": no_of_face,
            "face_x": face_x,
            "face_y": face_y,
            "face_w": face_w,
            "face_h": face_h,
            "left_eye_x": left_eye_x,
            "left_eye_y": left_eye_y,
            "right_eye_x": right_eye_x,
            "right_eye_y": right_eye_y,
            "nose_tip_x": nose_tip_x,
            "nose_tip_y": nose_tip_y,
            "mouth_x": mouth_x,
            "mouth_y": mouth_y,
            "face_conf": face_conf,
            "hand_count": hand_count,
            "left_hand_x": left_hand_x,
            "left_hand_y": left_hand_y,
            "right_hand_x": right_hand_x,
            "right_hand_y": right_hand_y,
            "head_pose": head_pose,
            "head_pitch": head_pitch,
            "head_yaw": head_yaw,
            "head_roll": head_roll,
            "gaze_on_script": gaze_on_script,
            "gaze_direction": gaze_direction,
            "gazePoint_x": gazePoint_x,
            "gazePoint_y": gazePoint_y,
            "pupil_left_x": pupil_left_x,
            "pupil_left_y": pupil_left_y,
            "pupil_right_x": pupil_right_x,
            "pupil_right_y": pupil_right_y
        }

        input_df = pd.DataFrame([input_data])[features]

        processed_data = preprocessor.transform(input_df)

        prediction = model.predict(processed_data)[0]

        probabilities = model.predict_proba(processed_data)[0]

        predicted_probability = probabilities[
            list(model.classes_).index(prediction)
        ]

        st.divider()
        st.subheader("Analysis Result")

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            if prediction == 1:
                st.error(
                    "⚠️ Potentially Suspicious Behaviour Detected"
                )
            else:
                st.success(
                    "✅ Behaviour Classified as Normal"
                )

        with result_col2:

            st.metric(
                "Predicted Class Probability",
                f"{predicted_probability * 100:.2f}%"
            )

        st.progress(float(predicted_probability))

        st.warning(
            "This is a model classification, not proof of cheating. "
            "Any flagged behaviour requires human review."
        )


# --------------------------------
# 7. ABOUT PROJECT PAGE
# --------------------------------

elif page == "About Project":

    st.title("About ExamGuard")

    st.subheader(
        "ML-Based Suspicious Behaviour Detection System"
    )

    st.write(
        """
        ExamGuard is a machine learning-based prototype
        designed to classify behavioural patterns in online exams.

        ### Technology Stack

        - Python
        - Pandas
        - Scikit-learn
        - Random Forest Classifier
        - One-Hot Encoding
        - Streamlit

        ### Model Information

        - Algorithm: Random Forest
        - Original input features: 31
        - Encoded features: 40
        - Dataset: Students Suspicious Behaviours Detection Dataset

        ### Objective

        To identify potentially suspicious behavioural patterns
        and support human review during online examinations.
        """
    )

    st.warning(
        "The model predicts dataset labels and cannot establish "
        "whether a student actually cheated. Predictions should "
        "never be used as the sole basis for disciplinary action."
    )

    st.divider()

    st.caption("ExamGuard | Machine Learning Project")
