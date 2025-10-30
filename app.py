from flask import Flask, render_template, request, jsonify
from textblob import TextBlob
import nltk
import plotly
import plotly.graph_objs as go
import json
import sqlite3
from datetime import datetime

nltk.download('punkt')

app = Flask(__name__)

# Database setup
def init_db():
    conn = sqlite3.connect('sentiment_analysis.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS analysis_history
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  text TEXT NOT NULL,
                  sentiment REAL,
                  subjectivity REAL,
                  category TEXT,
                  timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)''')
    conn.commit()
    conn.close()

# Initialize database
init_db()

def get_analysis_history():
    conn = sqlite3.connect('sentiment_analysis.db')
    c = conn.cursor()
    c.execute('SELECT * FROM analysis_history ORDER BY timestamp DESC LIMIT 10')
    rows = c.fetchall()
    conn.close()
    
    history = []
    for row in rows:
        history.append({
            'text': row[1],
            'sentiment': row[2],
            'subjectivity': row[3],
            'category': row[4],
            'timestamp': row[5]
        })
    return history

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/database')
def view_database():
    conn = sqlite3.connect('sentiment_analysis.db')
    c = conn.cursor()
    c.execute('SELECT * FROM analysis_history ORDER BY timestamp DESC')
    entries = c.fetchall()
    conn.close()
    
    return render_template('database.html', entries=entries)

@app.route('/analyze', methods=['POST'])
def analyze():
    if request.method == 'POST':
        text = request.form['text']
        blob = TextBlob(text)
        sentiment = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity
        
        # Determine sentiment category
        if sentiment > 0:
            category = 'Positive'
        elif sentiment < 0:
            category = 'Negative'
        else:
            category = 'Neutral'
        
        # Add to database
        conn = sqlite3.connect('sentiment_analysis.db')
        c = conn.cursor()
        c.execute('''INSERT INTO analysis_history 
                    (text, sentiment, subjectivity, category)
                    VALUES (?, ?, ?, ?)''',
                 (text, sentiment, subjectivity, category))
        conn.commit()
        conn.close()
        
        # Get updated history
        history = get_analysis_history()
        
        # Create sentiment trend graph
        sentiment_trend = create_sentiment_trend()
        
        # Create sentiment distribution pie chart
        sentiment_dist = create_sentiment_distribution()
        
        return render_template('result.html', 
                             text=text,
                             sentiment=sentiment,
                             subjectivity=subjectivity,
                             category=category,
                             history=history,
                             sentiment_trend=sentiment_trend,
                             sentiment_dist=sentiment_dist)

def create_sentiment_trend():
    conn = sqlite3.connect('sentiment_analysis.db')
    c = conn.cursor()
    c.execute('SELECT timestamp, sentiment FROM analysis_history ORDER BY timestamp DESC LIMIT 10')
    rows = c.fetchall()
    conn.close()
    
    timestamps = [row[0] for row in rows][::-1]  # Reverse to show chronological order
    sentiments = [row[1] for row in rows][::-1]
    
    trace = go.Scatter(
        x=timestamps,
        y=sentiments,
        mode='lines+markers',
        name='Sentiment Trend'
    )
    
    layout = go.Layout(
        title='Sentiment Trend Over Time',
        xaxis=dict(title='Time'),
        yaxis=dict(title='Sentiment Score')
    )
    
    fig = go.Figure(data=[trace], layout=layout)
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

def create_sentiment_distribution():
    conn = sqlite3.connect('sentiment_analysis.db')
    c = conn.cursor()
    c.execute('SELECT category, COUNT(*) FROM analysis_history GROUP BY category')
    rows = c.fetchall()
    conn.close()
    
    categories_count = dict(rows)
    positive = categories_count.get('Positive', 0)
    negative = categories_count.get('Negative', 0)
    neutral = categories_count.get('Neutral', 0)
    
    trace = go.Pie(
        labels=['Positive', 'Negative', 'Neutral'],
        values=[positive, negative, neutral],
        hole=.3
    )
    
    layout = go.Layout(
        title='Sentiment Distribution'
    )
    
    fig = go.Figure(data=[trace], layout=layout)
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

# Disable any authentication
app.config['LOGIN_DISABLED'] = True
app.secret_key = None

if __name__ == '__main__':
    # Allow access from anywhere on the local machine
    app.run(host='0.0.0.0', port=5000, debug=True, ssl_context=None)