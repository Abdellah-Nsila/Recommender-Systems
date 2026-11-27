import sys
from recommender.data import load_movies

def main() :
    d = load_movies()

if __name__ == "__main__" :
    sys.exit(main())