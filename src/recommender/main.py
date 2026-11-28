import sys

from recommender.data import load_movies

from recommender.model import ContentBasedModel


def main():
    movies = load_movies()
    model = ContentBasedModel().fit(movies)
    print(model.recommend("Avatar", 5))


if __name__ == "__main__":
    sys.exit(main())
