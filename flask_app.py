from flask import Flask, render_template, request
import pickle

from sklearn.metrics.pairwise import distance_metrics

app = Flask(__name__)
model = pickle.load(open("trained_model.pkl", "rb"))

@app.route("/", methods = ["GET", "POST"])
def predict_anxiety():
    if request.method == "GET":
        return render_template("home.html")
    elif request.method == "POST":
        age = int(request.form["age"])
        gender = int(request.form["gender"])
        sleep = float(request.form["sleep"])
        exercise = float(request.form["exercise"])
        coffee = int(request.form["coffee"])
        alcohol = int(request.form["alcohol"])
        smoke = int(request.form["smoke"])
        history = int(request.form["history"])
        stress = int(request.form["stress"])
        heart = int(request.form["heart"])
        breath = int(request.form["breath"])
        sweating = int(request.form["sweating"])
        dizziness = int(request.form["dizziness"])
        medic = int(request.form["medic"])
        therapy = int(request.form["therapy"])
        event = int(request.form["event"])
        diet = int(request.form["diet"])
        pred_arr = model.predict([[age, gender, sleep, exercise, coffee, alcohol, smoke, history, stress, heart, breath, sweating, dizziness, medic, therapy, event, diet]])
        op = round(pred_arr[0],2)
        if op <= 2:
            result = '''How it feels: Light tension, small worries, manageable.
                        Measures:
                        Do one deep breath with long exhale.
                        Stretch neck, shoulders, or hands.
                        Do a quick check-in: “What do I need right now?'''

        elif op <= 4:
            result = """How it feels: Intense fear, shaky breathing, panic attack sensations.
                        Measures:
                        - Focus only on breathing: short inhale, slow exhale.
                        - Sit down, lean forward slightly, feel your feet pressing into the ground.
                        - Hold a steady object and focus on its texture or temperature.
                        - If safe, reach out to someone (call/text).
                        - After it passes, rest and hydrate.
                        """

        elif op <= 6:
            result = """How it feels: Body tension, mind racing, harder to focus.
                        Measures:
                        Slow breathing (inhale 4 sec, exhale 6–8 sec).
                        Use a “thought parking lot” — write problems down and revisit later.
                        Do a physical release: shake out arms, roll shoulders, stretch."""

        elif op <= 8:
            result = '''How it feels: Strong physical symptoms, rapid heartbeat, overwhelming thoughts.
                        Measures:
                        Use cold exposure (cold water, ice cube, cool air).
                        Strong grounding:
                        4-3-2-1 technique (4 things you see, etc.)
                        Repeat a calming phrase like: “This is uncomfortable, not dangerous.”
                        Step away from triggers if possible.'''

        elif op <= 10:
            result = '''How it feels: Intense fear, shaky breathing, panic attack sensations.
                        Measures:
                        Focus only on breathing: short inhale, slow exhale.
                        Sit down, lean forward slightly, feel your feet pressing into the ground.
                        Hold a steady object and focus on its texture or temperature.
                        If safe, reach out to someone (call/text).
                        After it passes, rest and hydrate.'''

        return render_template("result.html", prediction = result , output = op)


if __name__ == "__main__":
    app.run(debug=True)