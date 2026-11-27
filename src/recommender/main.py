import sys
from recommender.config import load_settings
from recommender.data import table

def main() :
    print("Hello World")
    settings = load_settings()
    print(settings.data_dir)
    print(settings.port)
    table()
    

if __name__ == "__main__" :
    sys.exit(main())