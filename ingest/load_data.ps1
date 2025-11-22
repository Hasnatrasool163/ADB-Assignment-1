$MONGO_URI = "mongodb://localhost:27017/goodbooks"

$DATASET = "C:\Users\HF\Desktop\goodbooks-api\dataset"

mongoimport --uri $MONGO_URI --collection books     --type csv --headerline --file "$DATASET\books.csv"
mongoimport --uri $MONGO_URI --collection ratings   --type csv --headerline --file "$DATASET\ratings.csv"
mongoimport --uri $MONGO_URI --collection tags      --type csv --headerline --file "$DATASET\tags.csv"
mongoimport --uri $MONGO_URI --collection book_tags --type csv --headerline --file "$DATASET\book_tags.csv"
mongoimport --uri $MONGO_URI --collection to_read   --type csv --headerline --file "$DATASET\to_read.csv"

