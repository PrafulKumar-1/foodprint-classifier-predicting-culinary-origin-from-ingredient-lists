import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
import nltk

# Download required NLTK data (only needs to be done once)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

from nltk.corpus import stopwords

# Synthetic dataset
data = {
    'ingredients': [
        'tomato, basil, garlic, olive oil',
        'soy sauce, ginger, garlic, sesame oil',
        'cumin, coriander, chili powder, tomato',
        'butter, flour, sugar, vanilla extract',
        'fish sauce, lime, chili, cilantro'
    ],
    'cuisine': [
        'Italian',
        'Chinese',
        'Mexican',
        'American',
        'Thai'
    ]
}

df = pd.DataFrame(data)

# Text Preprocessing
def preprocess_ingredients(ingredients):
    ingredients = ingredients.lower()
    tokens = word_tokenize(ingredients)
    stop_words = set(stopwords.words('english'))
    tokens = [w for w in tokens if not w in stop_words]
    stemmer = PorterStemmer()
    tokens = [stemmer.stem(w) for w in tokens]
    return ' '.join(tokens)

df['processed_ingredients'] = df['ingredients'].apply(preprocess_ingredients)

# Feature Extraction: TF-IDF
tfidf_vectorizer = TfidfVectorizer()
X = tfidf_vectorizer.fit_transform(df['processed_ingredients'])
y = df['cuisine']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Model Training: Naive Bayes
model = MultinomialNB()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy}")
print(classification_report(y_test, y_pred))

# Example prediction on new data
new_recipe = ['ginger, garlic, noodles, soy sauce']
new_recipe_processed = [preprocess_ingredients(recipe) for recipe in new_recipe]
new_recipe_vectorized = tfidf_vectorizer.transform(new_recipe_processed)
prediction = model.predict(new_recipe_vectorized)
print(f"Predicted cuisine for new recipe: {prediction}")