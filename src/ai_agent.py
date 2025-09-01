import chromadb
import json
import os
from openai import OpenAI
from dotenv import find_dotenv, load_dotenv
from pathlib import Path
from src.database import BookDatabase, get_summary_by_title

env_path = find_dotenv(usecwd=True)
load_dotenv(env_path, override=True)
key = os.getenv("OPENAI_API_KEY")



class SmartLibrarian:
    def __init__(self):
        self.openai_client = OpenAI()
        self.db = BookDatabase()
        
        # Define the function tool for OpenAI
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_summary_by_title",
                    "description": "Get a detailed summary for a specific book title. Use this after recommending a book to provide more details.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "title": {
                                "type": "string",
                                "description": "The exact title of the book"
                            }
                        },
                        "required": ["title"]
                    }
                }
            }
        ]
        
        # System prompt for the librarian
        self.system_prompt = """You are a Smart Librarian AI assistant. Your job is to:

1. Help users find books based on their interests, themes, or preferences
2. Use the book database to find relevant recommendations
3. Provide conversational, friendly book recommendations
4. After making a recommendation, automatically use the get_summary_by_title tool to provide detailed information

When a user asks for book recommendations:
- Search the available books for the best matches
- Recommend 1-2 books that fit their request
- Explain why these books match their interests
- Use the get_summary_by_title function to provide detailed summaries

Be conversational, enthusiastic about books, and helpful. Always provide reasoning for your recommendations."""

    def search_and_recommend(self, user_query: str, max_recommendations: int = 2):
        """Search for books and return recommendations with context"""
        results = self.db.search_books(user_query, n_results=max_recommendations)
        
        if not results or not results['documents'][0]:
            return "Nu am găsit cărți relevante pentru căutarea ta. Poți să încerci o altă descriere?"
        
        # Format search results for the AI
        recommendations = []
        for i, metadata in enumerate(results['metadatas'][0]):
            similarity_score = 1 - results['distances'][0][i]  # Convert distance to similarity
            recommendations.append({
                "title": metadata['title'],
                "author": metadata['author'],
                "genre": metadata['genre'],
                "themes": metadata['themes'],
                "similarity_score": similarity_score
            })
        
        return recommendations

    def chat_with_librarian(self, user_message: str):
        """Main chat function that handles user queries and tool calling"""
        
        # Step 1: Search for relevant books
        recommendations = self.search_and_recommend(user_message)
        
        if isinstance(recommendations, str):  # Error message
            return recommendations
        
        # Step 2: Create context for GPT
        context = f"""
User query: "{user_message}"

Available book recommendations from the database:
"""
        for rec in recommendations:
            context += f"""
- Title: {rec['title']}
- Author: {rec['author']}  
- Genre: {rec['genre']}
- Themes: {rec['themes']}
- Relevance score: {rec['similarity_score']:.2f}
"""
        
        # Step 3: Get GPT response with function calling
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": context}
        ]
        
        try:
            # Initial GPT call
            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                tools=self.tools,
                tool_choice="auto",
                temperature=0.7,
                max_tokens=1000
            )
            
            # Process the response
            return self._process_response(response, messages)
            
        except Exception as e:
            return f"Scuze, am întâmpinat o problemă: {str(e)}"
    
    def _process_response(self, response, messages):
        """Process GPT response and handle function calls"""
        message = response.choices[0].message
        
        # Add assistant message to conversation
        messages.append({
            "role": "assistant", 
            "content": message.content,
            "tool_calls": message.tool_calls
        })
        
        final_response = message.content or ""
        
        # Handle function calls
        if message.tool_calls:
            for tool_call in message.tool_calls:
                if tool_call.function.name == "get_summary_by_title":
                    # Parse arguments
                    function_args = json.loads(tool_call.function.arguments)
                    title = function_args.get('title')
                    
                    # Call our function
                    summary = get_summary_by_title(title)
                    
                    # Add function result to messages
                    messages.append({
                        "role": "tool",
                        "content": summary,
                        "tool_call_id": tool_call.id
                    })
            
            # Get final response from GPT with function results
            try:
                final_completion = self.openai_client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=messages,
                    temperature=0.7,
                    max_tokens=1000
                )
                
                final_response = final_completion.choices[0].message.content
                
            except Exception as e:
                final_response += f"\n\nNote: Could not get detailed summary due to: {str(e)}"
        
        return final_response