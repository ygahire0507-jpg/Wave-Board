from flask import Flask, render_template, jsonify
from firstdemo import start_wavewrite
import os

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/start', methods=['POST'])
def start_writing():
    start_wavewrite()
    
    result = "Python code executed successfully!"
    return jsonify({'message': result})

@app.route('/library')
def library():
    folder = os.path.join(app.static_folder, 'library')

    if not os.path.exists(folder):
        os.makedirs(folder)

    images = [f for f in os.listdir(folder) if f.lower().endswith('.png')]
    images.sort(reverse=True)

    return render_template("library.html", images=images)

@app.route('/reset_library', methods=['POST'])
def reset_library():
    folder = os.path.join(app.static_folder, 'library')

    if not os.path.exists(folder):
        return jsonify({'message': 'Library folder not found.'})

    deleted = 0

    for file in os.listdir(folder):
        if file.lower().endswith('.png'):
            os.remove(os.path.join(folder, file))
            deleted += 1

    return jsonify({'message': f'{deleted} images deleted successfully.'})    

if __name__ == '__main__':
    app.run(debug=True)