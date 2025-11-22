from fastapi import FastAPI, HTTPException
from pymongo import MongoClient
from pydantic import BaseModel
import os

app = FastAPI()

MONGO_URI = os.getenv("MONGO_URI")
client = MongoClient(MONGO_URI)
db = client[os.getenv("DB_NAME", "goodbooks")]
books_col = db["books"]  


class Book(BaseModel):
    book_id: int
    title: str
    authors: str
    average_rating: float | None = None
    image_url: str | None = None


@app.get("/")
def root():
    return {"message": "Welcome to GoodBooks API"}


@app.get("/books")
def list_books(skip: int = 0, limit: int = 10, sort: str = "book_id"):
    books = list(books_col.find({}, {"_id": 0}).sort(sort, 1).skip(skip).limit(limit))
    return books


@app.get("/books/{book_id}")
def get_book(book_id: int):
    book = books_col.find_one({"book_id": book_id}, {"_id": 0})
    if not book:
        raise HTTPException(status_code=404, detail="Book not found")
    return book


@app.get("/books/search")
def search_books(q: str):
    books = list(books_col.find({"title": {"$regex": q, "$options": "i"}}, {"_id": 0}))
    return books


@app.post("/books/add")
def add_book(book: Book):
    existing = books_col.find_one({"book_id": book.book_id})
    if existing:
        raise HTTPException(status_code=400, detail="Book with this ID already exists")
    books_col.insert_one(book.dict())
    return {"message": "Book added successfully", "book": book.dict()}
