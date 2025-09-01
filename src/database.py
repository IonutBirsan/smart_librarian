import chromadb
import json
import os
from openai import OpenAI
from dotenv import find_dotenv, load_dotenv
from pathlib import Path


env_path = find_dotenv(usecwd=True)
load_dotenv(env_path, override=True)
key = os.getenv("OPENAI_API_KEY")


# Detailed summaries for the tool
book_summaries_dict = {
    "The Hobbit": (
        "Bilbo Baggins, un hobbit confortabil și fără aventuri, este luat prin surprindere "
        "atunci când este invitat într-o misiune de a recupera comoara piticilor păzită de dragonul Smaug. "
        "Pe parcursul călătoriei, el descoperă curajul și resursele interioare pe care nu știa că le are. "
        "Povestea este plină de creaturi fantastice, prietenii neașteptate și momente tensionate."
    ),
    "1984": (
        "Romanul lui George Orwell descrie o societate distopică aflată sub controlul total al statului. "
        "Oamenii sunt supravegheați constant de Big Brother, iar gândirea liberă este considerată crimă. "
        "Winston Smith, personajul principal, încearcă să reziste acestui regim opresiv. "
        "Este o poveste despre libertate, adevăr și manipulare ideologică."
    ),
    "To Kill a Mockingbird": (
        "Harper Lee ne prezintă povestea lui Scout Finch, o fetiță care crește în sudul American al anilor 1930. "
        "Tatăl ei, Atticus Finch, apără un bărbat de culoare acuzat pe nedrept de viol. "
        "Cartea explorează prejudecățile rasiale, justiția morală și pierderea inocenței. "
        "Este o lecție profundă despre curaj și integritate în fața adversității."
    ),
    "Pride and Prejudice": (
        "Elizabeth Bennet, o tânără inteligentă și independentă, navighează prin complexitățile societății engleze din secolul al XIX-lea. "
        "Relația ei cu mândrul Mr. Darcy evoluează de la neînțelegeri și prejudecăți la dragoste adevărată. "
        "Jane Austen critică cu eleganță clasele sociale și explorează natura adevăratei iubiri. "
        "O poveste atemporală despre dragoste, mândrie și depășirea primelor impresii."
    ),
    "The Great Gatsby": (
        "Jay Gatsby își dedică viața să o reconquiste pe Daisy Buchanan în America anilor 1920. "
        "Prin ochii lui Nick Carraway, asistăm la corupția visului american și la goala societate a bogaților. "
        "Fitzgerald creează o critică devastatoare a decadenței și superficialității epocii Jazz. "
        "O tragedie despre obsesie, iluzie și imposibilitatea de a retrăi trecutul."
    ),
    "Harry Potter and the Philosopher's Stone": (
        "Harry Potter descoperă în ziua de 11 ani că este un vrăjitor și este acceptat la Hogwarts. "
        "Alături de prietenii săi Ron și Hermione, el învață despre magie și își descoperă propria identitate. "
        "Cartea explorează teme despre prietenie, curaj și lupta între bine și rău. "
        "Harry își confruntă trecutul și face primii pași în lumea magică care îi aparține."
    ),
    "The Lord of the Rings": (
        "Frodo Baggins moștenește Inelul Puterii și trebuie să îl distrugă pentru a salva Middle-earth. "
        "Alături de Găsdalga din Nouă, el pornește într-o călătorie epică plină de pericole. "
        "Tolkien creează o lume bogată cu limbi, culturi și istorii complexe. "
        "O poveste despre prietenie, sacrificiu și triumful speranței asupra întunericului."
    ),
    "Jane Eyre": (
        "Jane Eyre, o orfană care supraviețuiește unei copilării dificile, devine guvernantă la Thornfield Hall. "
        "Relația ei cu misteriosul Edward Rochester este complicată de secrete întunecate din trecutul acestuia. "
        "Charlotte Brontë explorează teme despre independența feminină și egalitatea în dragoste. "
        "O poveste gotică despre iubire, moralitate și găsirea propriei identități."
    ),
    "The Catcher in the Rye": (
        "Holden Caulfield, un adolescent deziluzionat, rătăcește prin New York după ce este dat afară din școala pregătitoare. "
        "El critică falsitatea lumii adulților și se simte alienat de societate. "
        "Salinger surprinde perfect anxietatea și confuzia adolescenței. "
        "O explorare crudă a maturizării și a dificultății de a găsi autenticitate într-o lume falsă."
    ),
    "Dune": (
        "Paul Atreides devine liderul unui popor de guerilieri pe planeta deșertică Arrakis. "
        "El trebuie să navigheze prin intrigi politice complexe și să controleze resursa cea mai valoroasă din univers - condimentul. "
        "Frank Herbert creează o operă de science fiction care explorează ecologia, religia și puterea. "
        "O saga epică despre profeție, supraviețuire și consecințele neașteptate ale mesianismului."
    ),
    "The Chronicles of Narnia": (
        "Patru copii descoperă lumea magică Narnia prin dulapul unei case vechi. "
        "Ei devin regi și regine și luptă alături de leul Aslan împotriva Vrăjitoarei Albe. "
        "C.S. Lewis combină aventura cu alegoria creștină în povești atemporale. "
        "O serie despre curaj, sacrificiu și triumful binelui asupra răului."
    ),
    "Gone Girl": (
        "Când Amy Dunne dispare în ziua aniversării căsătoriei, soțul ei Nick devine principalul suspect. "
        "Pe măsură ce investigația progresează, se dezvăluie secrete întunecate despre căsnicia lor. "
        "Gillian Flynn explorează aspectele psihologice ale relațiilor și manipularea media. "
        "Un thriller psihologic despre înșelăciune, narcisism și măștile pe care le purtăm în relații."
    )
}

class BookDatabase:
    def __init__(self):
        self.client = chromadb.PersistentClient(path="./chroma_db")
        self.collection_name = "book_summaries"
        self.openai_client = OpenAI()
        
    def create_collection(self):
        """Create or get the book summaries collection"""
        try:
            # Delete existing collection if it exists (for fresh start)
            self.client.delete_collection(self.collection_name)
        except:
            pass
            
        collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"description": "Book summaries for recommendations"}
        )
        return collection
    
    def get_embedding(self, text: str) -> list:
        """Get embedding from OpenAI"""
        try:
            response = self.openai_client.embeddings.create(
                model="text-embedding-3-small",
                input=text
            )
            return response.data[0].embedding
        except Exception as e:
            print(f"Error getting embedding: {e}")
            return None
    
    def load_books_to_chroma(self):
        """Load book summaries into ChromaDB with embeddings"""
        collection = self.create_collection()
        
        # Load book data
        try:
            with open('data/book_summaries.json', 'r', encoding='utf-8') as f:
                books = json.load(f)
        except FileNotFoundError:
            print("Error: book_summaries.json not found in data/ folder")
            return None
        
        documents = []
        metadatas = []
        ids = []
        embeddings = []
        
        print("Generating embeddings for books...")
        for i, (title, book_info) in enumerate(books.items()):
            # Create searchable text combining summary and themes
            searchable_text = f"Title: {title}. {book_info['short_summary']} Themes: {', '.join(book_info['themes'])}. Genre: {book_info['genre']}"
            
            # Get embedding
            print(f"Processing {i+1}/{len(books)}: {title}")
            embedding = self.get_embedding(searchable_text)
            
            if embedding is None:
                print(f"Failed to get embedding for {title}")
                continue
            
            documents.append(searchable_text)
            metadatas.append({
                "title": title,
                "author": book_info["author"],
                "genre": book_info["genre"],
                "themes": ", ".join(book_info["themes"])  # Convert list to string
            })
            ids.append(f"book_{i}")
            embeddings.append(embedding)
        
        # Add to collection
        collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids,
            embeddings=embeddings
        )
        
        print(f"Successfully loaded {len(documents)} books into ChromaDB!")
        return collection
    
    def search_books(self, query: str, n_results: int = 3):
        """Search for books based on user query"""
        try:
            collection = self.client.get_collection(self.collection_name)
        except:
            print("Collection not found. Please run load_books_to_chroma() first.")
            return None
        
        # Get query embedding
        query_embedding = self.get_embedding(query)
        if query_embedding is None:
            return None
        
        # Search in ChromaDB
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=['documents', 'metadatas', 'distances']
        )
        
        return results

def get_summary_by_title(title: str) -> str:
    """Get detailed summary for a specific book title"""
    if title in book_summaries_dict:
        return book_summaries_dict[title]
    else:
        return f"Sorry, detailed summary not available for '{title}'"