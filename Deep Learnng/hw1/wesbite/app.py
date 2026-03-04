try:
    from flask import Flask, render_template, request
    import pickle
    from tensorflow.keras.models import load_model
except  Exception as e:
    exit(f"Error -. {e}")
app = Flask(__name__)

model_path_pkl = r"C:\Users\arran\OneDrive\Desktop\python\Deep Learnng\hw1\wesbite\models\tfidf_vectorizer.pkl"
model_path_h5 = r"C:\Users\arran\OneDrive\Desktop\python\Deep Learnng\hw1\wesbite\models\spam_model.h5"

#load DL model
#vectorixer
with open(model_path_pkl, 'rb') as f:
    vectorizer = pickle.load(f)

# Load actual moddel
model =load_model(model_path_h5)


#wesbite:

#creating home
@app.route("/")
def home():
    return render_template("Home.html")

#creating spam model
@app.route("/spam",methods = ["GET","POST"])
def spam():
    #setting values clean
    prediction = None
    email_text = ""

    if request.method == "POST":    #if the request is asking to post then: 

        #get usr input
        email_text = request.form['email']

        #prediction ffrom Dl model
        X_new = vectorizer.transform([email_text]).toarray()
        result = model.predict(X_new)

        #getting prediction
        prediction = "SPAM" if result[0] > 0.5 else "NOT SPAM"

    #returning to website    
    return render_template("Spam.html" , prediction = prediction , email_text = email_text)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)