from pydantic import BaseModel


class Item(BaseModel):
    name: str
    price: float


class Order(BaseModel):
    items: list[Item]
    customer: str


async def test_order(writer):
    order = await writer(Order, "Jason ordered an Apple for 0.50, Bread for 2.00, and Milk for 1.50.")
    assert order.customer.lower() == "jason"
    assert sorted((item.name.lower(), item.price) for item in order.items) == [
        ("apple", 0.5),
        ("bread", 2.0),
        ("milk", 1.5),
    ]


class Book(BaseModel):
    title: str
    author: str
    genre: str
    isbn: str


class LibraryRecord(BaseModel):
    books: list[Book]
    visitor: str
    library_id: str


async def test_book_records(writer):
    expected = [
        ("The Great Adventure", "Jane Doe", "Fantasy", "1234567890"),
        ("History of Tomorrow", "John Smith", "Non-Fiction", "0987654321"),
    ]
    text = "Jason visited library LIB123456 and checked out these books.\n" + "\n".join(
        f"Title: {title}, Author: {author}, Genre: {genre}, ISBN: {isbn}" for title, author, genre, isbn in expected
    )
    record = await writer(LibraryRecord, text)
    assert record.visitor.lower() == "jason"
    assert record.library_id == "LIB123456"
    assert sorted((b.title, b.author, b.genre, b.isbn) for b in record.books) == sorted(expected)
