import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

# Sample movie data (replace with actual dataset)
movies_data = {
    'movie_id': list(range(1,16)),
    'title': [
        'The Matrix','Inception','The Dark Knight','Interstellar','Blade Runner',
        'Avatar','Titanic','Gladiator','The Avengers','Jurassic Park',
        'Iron Man','The Lion King','Spider-Man','Doctor Strange','Black Panther'
    ],
    'genres': [
        'Sci-Fi Action','Sci-Fi Thriller','Action Crime','Sci-Fi Drama','Sci-Fi Noir',
        'Sci-Fi Adventure','Romance Drama','Action History','Action Sci-Fi','Adventure Sci-Fi',
        'Action Sci-Fi','Animation Family','Action Adventure','Fantasy Action','Action Sci-Fi'
    ],
    'rating': [
        8.7,8.8,9.0,8.6,8.1,
        7.9,7.8,8.5,8.0,8.2,
        7.9,8.5,7.4,7.5,7.3
    ],
    'overview': [
        'A hacker discovers the truth about reality and fights machines.',
        'A thief enters dreams to steal secrets.',
        'Batman faces the Joker in Gotham city.',
        'Astronauts travel through a wormhole to save humanity.',
        'A detective hunts bioengineered humans.',
        'A marine explores an alien planet called Pandora.',
        'A tragic love story aboard the Titanic ship.',
        'A Roman general seeks revenge after betrayal.',
        'Earths heroes unite to stop an alien invasion.',
        'Scientists bring dinosaurs back to life.',
        'A billionaire builds a powerful iron suit.',
        'A lion cub becomes king after tragedy.',
        'A young hero gains spider powers.',
        'A surgeon learns mystical magic.',
        'A king protects Wakanda with advanced technology.'
    ]
}

class MovieRecommender:
    def __init__(self, movies_data):
        self.df = pd.DataFrame(movies_data)
        self.tfidf = TfidfVectorizer(stop_words='english')
        self.scaler = MinMaxScaler()
        
        # Create TF-IDF matrix for genres and overview
        self.genre_vectorizer = TfidfVectorizer(stop_words='english')
        self.overview_vectorizer = TfidfVectorizer(stop_words='english')

        self.genre_matrix = self.genre_vectorizer.fit_transform(self.df['genres'])
        self.overview_matrix = self.overview_vectorizer.fit_transform(self.df['overview'])

        # Normalize ratings
        self.normalized_ratings = self.scaler.fit_transform(self.df[['rating']].values)

    def get_recommendations(self, movie_title, n_recommendations=3):
        try:
            # Find movie index
            movie_idx = self.df[self.df['title'].str.lower().str.contains(movie_title.lower())].index[0]

            # Calculate similarity scores
            genre_sim = cosine_similarity(self.genre_matrix[movie_idx], self.genre_matrix)[0]
            overview_sim = cosine_similarity(self.overview_matrix[movie_idx], self.overview_matrix)[0]
            rating_scores = self.normalized_ratings.flatten()
            
            # Combine scores (weighted: 40% genres, 40% overview, 20% rating)
            combined_scores = 0.4 * genre_sim + 0.4 * overview_sim + 0.2 * rating_scores
            
            # Get top N similar movies (excluding input movie)
            similar_indices = combined_scores.argsort()[::-1]
            similar_indices = [i for i in similar_indices if i != movie_idx]
            similar_indices = similar_indices[:n_recommendations]

            # Prepare recommendations
            recommendations = []
            for idx in similar_indices:
                recommendations.append({
                    'title': self.df.iloc[idx]['title'],
                    'genres': self.df.iloc[idx]['genres'],
                    'rating': self.df.iloc[idx]['rating'],
                    'similarity_score': round(combined_scores[idx], 3)
                })
            
            return recommendations
            
        except IndexError:
            return [{"error": "Movie not found in database"}]

# Example usage
if __name__ == "__main__":
    recommender = MovieRecommender(movies_data)
    
    # Get recommendations for a movie
    movie_to_recommend = input("Enter movie name :")
    recommendations = recommender.get_recommendations(movie_to_recommend)
    
    print(f"Recommendations for {movie_to_recommend}:")
    for rec in recommendations:
        if "error" in rec:
            print(rec["error"])
        else:
            print(f"- {rec['title']} ({rec['genres']}, Rating: {rec['rating']}, "
                  f"Similarity: {rec['similarity_score']})")