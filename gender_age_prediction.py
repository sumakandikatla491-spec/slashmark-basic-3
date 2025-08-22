import cv2
import numpy as np
from keras.models import load_model

# Load pre-trained models (replace with your model paths)
age_model = load_model('age_model.h5')  # Age prediction model
gender_model = load_model('gender_model.h5')  # Gender prediction model

# Load OpenCV's pre-trained face detection model (Haar Cascade)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Function to preprocess the image and predict age & gender
def predict_age_and_gender(image):
    # Convert the image to grayscale for face detection
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Detect faces in the image
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    # Iterate through each face detected
    for (x, y, w, h) in faces:
        # Crop the face from the image
        face = image[y:y + h, x:x + w]
        
        # Resize face image to match input size for the model (224x224)
        face_resized = cv2.resize(face, (224, 224))

        # Normalize the image (values between 0 and 1)
        face_normalized = face_resized / 255.0
        
        # Reshape for the model input
        face_reshaped = np.expand_dims(face_normalized, axis=0)

        # Predict gender (0 for female, 1 for male)
        gender_pred = gender_model.predict(face_reshaped)
        gender = 'Male' if gender_pred[0][0] > 0.5 else 'Female'
        
        # Predict age (Age model output as an integer)
        age_pred = age_model.predict(face_reshaped)
        age = int(age_pred[0])

        # Draw rectangle around the face and put text with age and gender
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(image, f'{gender}, Age: {age}', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # Display the image with predictions
    cv2.imshow("Gender & Age Prediction", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Load an image for testing (replace 'test_image.jpg' with your image)
img = cv2.imread('test_image.jpg')

# Predict and display the results
predict_age_and_gender(img)
