# Ticket Classifer Mini Project
# Here we are teaching a model to read support tickets and predict in which category they belong.
# This is supervised learning, because we are providing the model with labeled examples of tickets and their categories.

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Sample labeled dataset.
tickets = [
    # Billing
    ("I was charged twice for my subscription this month", "Billing"),
    ("My invoice shows the wrong amount, please refund", "Billing"),
    ("Can I get a receipt for last month's payment?", "Billing"),
    ("Double billing on my card again this cycle", "Billing"),
    ("Why was I charged after I cancelled my plan?", "Billing"),
    ("The discount code didn't apply at checkout", "Billing"),
    ("I need a GST invoice for our company account", "Billing"),
    ("My card was declined but the amount was still deducted", "Billing"),
    ("Please explain the extra charge on my last bill", "Billing"),
    ("I want to switch from monthly to yearly billing", "Billing"),
    ("I was charged twice for the same order", "Billing"),
    ("Why did my subscription price increase this month?", "Billing"),
    ("I did not receive my payment confirmation email", "Billing"),
    ("Can you help me update my billing information?", "Billing"),
    ("I was charged for a service I never purchased", "Billing"),
    ("How can I change my payment method?", "Billing"),
    ("My refund has not been credited to my account yet", "Billing"),
    ("Why is there an unexpected charge on my credit card?", "Billing"),
    ("Can I get a refund for my recent subscription payment?", "Billing"),
    ("How do I cancel my current subscription?", "Billing"),
    # Technical
    ("The app crashes every time I upload a file", "Technical"),
    ("The website is not loading properly", "Technical"),
    ("I cannot log in to my account", "Technical"),
    ("The application keeps freezing when I open it", "Technical"),
    ("I am getting an error when trying to upload a document", "Technical"),
    ("The file upload is failing repeatedly", "Technical"),
    ("The app is very slow after the latest update", "Technical"),
    ("I cannot download the report from the application", "Technical"),
    ("The dashboard is showing an error message", "Technical"),
    ("My account keeps getting logged out automatically", "Technical"),
    ("The application crashes when I open the dashboard", "Technical"),
    ("I am unable to reset my password", "Technical"),
    ("The website shows a blank screen after login", "Technical"),
    ("The search function is not working", "Technical"),
    ("I cannot upload PDF files to the application", "Technical"),
    ("The app stops responding when I click submit", "Technical"),
    ("I am getting a server error while using the application", "Technical"),
    ("The notification feature is not working", "Technical"),
    ("The application is taking too long to load", "Technical"),
    ("I cannot access my account after the latest update", "Technical"),
    # Account
    ("I forgot my account password", "Account"),
    ("How can I reset my password?", "Account"),
    ("I cannot access my account", "Account"),
    ("I want to change my account email address", "Account"),
    ("How do I update my profile information?", "Account"),
    ("I forgot the email address associated with my account", "Account"),
    ("How can I change my username?", "Account"),
    ("I want to deactivate my account", "Account"),
    ("Please help me delete my account", "Account"),
    ("How can I reactivate my account?", "Account"),
    ("My account has been locked", "Account"),
    ("I received a notification that my account was locked", "Account"),
    ("How do I change my phone number?", "Account"),
    ("I want to update my personal information", "Account"),
    ("I cannot verify my account", "Account"),
    ("My account verification is not working", "Account"),
    ("How can I enable two-factor authentication?", "Account"),
    ("I lost access to my registered phone number", "Account"),
    ("Someone changed my account information without my permission", "Account"),
    ("I want to change the email linked to my account", "Account"),
]


texts = [ticket[0] for ticket in tickets]
labels = [ticket[1] for ticket in tickets]

# Text Number (TF-IDF) Vectorization
# ngram_range = (1, 2) means we will consider both unigrams (single words) and bigrams (pairs of consecutive words) when creating the TF-IDF features. This allows the model to capture more context from the text data.
vectorizer = TfidfVectorizer(ngram_range=(1, 2))
X = vectorizer.fit_transform(texts)


x_train, x_test, y_train, y_test = train_test_split(
    X, labels, test_size=0.2, random_state=42, stratify=labels
)
model = LogisticRegression(C=10)
model.fit(x_train, y_train)

# Save the trained model and vectorizer to disk for later use in the FastAPI app
joblib.dump(model, "ticket_classifier_model.pkl")
joblib.dump(vectorizer, "ticket_classifier_vectorizer.pkl")

# Evaluate the model
y_pred = model.predict(x_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"Model Accuracy: {accuracy:.2f}")
print("Classification Report:")
print(classification_report(y_test, y_pred, zero_division=0))


# Test
# user_text = input("Enter your ticket text: ")
# new_vec = vectorizer.transform([user_text])

# predict_category = model.predict(new_vec)[0]

# print("Predict Category: ", predict_category)
