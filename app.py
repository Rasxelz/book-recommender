# app.py
from flask import Flask, render_template, request, redirect, url_for, flash
from recommender import hybrid_recommendations, get_book_details
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from models import db, User, Favorite 

app = Flask(__name__)
app.config['SECRET_KEY'] = 'supersecretkey'  # Ganti dengan yang aman di production
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///database.db'

# Inisialisasi database dan login manager
db.init_app(app)

# Pastikan tabel dibuat saat aplikasi pertama kali dijalankan,
# atau saat perintah 'flask create-db' dijalankan
with app.app_context():
    db.create_all()

login_manager = LoginManager()
login_manager.login_view = 'login' 
login_manager.init_app(app)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# --- Tambahan untuk membuat tabel via CLI (opsional tapi disarankan untuk development) ---
@app.cli.command('create-db')
def create_db_command():
    """Creates the database tables."""
    db.create_all()
    print('Database tables created.')
# ---------------------------------------------------------------------------------------

@app.route('/', methods = ['GET', 'POST'])
def index():
    books = []
    query = ""
    if request.method == 'POST':
        query = request.form.get('title', '').strip()
        books = hybrid_recommendations(query)
    return render_template('index.html', books = books, query = query)

@app.route('/book/<title>')
def book_detail(title):
    book = get_book_details(title)
    if not book:
        return "Book not found", 404

    is_favorite = False
    if current_user.is_authenticated:
        favorite = Favorite.query.filter_by(user_id=current_user.id, book_isbn=book['ISBN']).first()
        if favorite:
            is_favorite = True

    return render_template('detail.html', book=book, is_favorite=is_favorite)

@app.route("/login", methods = ["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form['username']
        password = request.form['password']
        user = User.query.filter_by(username = username).first()
        if user and user.password == password: # Ini belum aman, nanti kita perbaiki pakai hashing
            login_user(user)
            return redirect(url_for('index'))
        flash('Invalid username or password')
    return render_template("login.html")

@app.route("/register", methods = ["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form['username']
        password = request.form['password']
        if User.query.filter_by(username = username).first():
            flash("Username already exists")
        else :
            new_user = User(username = username, password = password) # Ini belum aman, nanti kita perbaiki pakai hashing
            db.session.add(new_user)
            db.session.commit()
            flash("Registration successful. Please log in.")
            return redirect(url_for("login"))
    return render_template("register.html")

@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("index"))

@app.route("/add_to_favorites/<isbn>")
@login_required
def add_to_favorites(isbn):
    if not current_user.is_authenticated:
        flash("Please log in to add books to your favorites.")
        return redirect(url_for('login'))

    existing_favorite = Favorite.query.filter_by(user_id=current_user.id, book_isbn=isbn).first()
    if existing_favorite:
        flash("This book is already in your favorites.")
    else:
        new_favorite = Favorite(user_id=current_user.id, book_isbn=isbn)
        db.session.add(new_favorite)
        db.session.commit()
        flash("Book added to favorites!")
    
    book_title = request.args.get('book_title')
    if book_title:
        return redirect(url_for('book_detail', title=book_title))
    return redirect(url_for('index'))

@app.route("/remove_from_favorites/<isbn>")
@login_required
def remove_from_favorites(isbn):
    if not current_user.is_authenticated:
        flash("Please log in to manage your favorites.")
        return redirect(url_for('login'))

    favorite_to_delete = Favorite.query.filter_by(user_id=current_user.id, book_isbn=isbn).first()
    if favorite_to_delete:
        db.session.delete(favorite_to_delete)
        db.session.commit()
        flash("Book removed from favorites.")
    else:
        flash("This book was not found in your favorites.")
    
    return redirect(url_for('favorites'))

@app.route("/favorites")
@login_required
def favorites():
    if not current_user.is_authenticated:
        flash("Please log in to view your favorites.")
        return redirect(url_for('login'))

    user_favorites = Favorite.query.filter_by(user_id=current_user.id).all()
    
    favorite_books_details = []
    for fav in user_favorites:
        book_detail = get_book_details(fav.book_isbn, by_isbn=True)
        if book_detail:
            favorite_books_details.append({
                'title': book_detail['Book-Title'],
                'author_name': book_detail['Book-Author'],
                'isbn': book_detail['ISBN']
            })
    
    return render_template('favorites.html', favorite_books=favorite_books_details)


if __name__ == "__main__":
    app.run(debug = True)