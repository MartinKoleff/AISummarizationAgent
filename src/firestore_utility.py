from google.cloud import firestore
from langchain_google_firestore import FirestoreChatMessageHistory

# Initialize Firestore client and retrieve chat history
def retrieve_chat_history():
    PROJECT_ID = "uni"
    SESSION_ID = "test_session"
    COLLECTION_NAME = "chat_history"

    # Initialize Firestore Client
    print("\n--- Initializing Firestore Client... ---")
    client = firestore.Client(project=PROJECT_ID)

    # Initialize Firestore Chat Message History
    print("\n--- Initializing Firestore Chat Message History... ---")
    chat_history = FirestoreChatMessageHistory(
        session_id=SESSION_ID,
        collection=COLLECTION_NAME,
        client=client,
    )

    print("Chat History Initialized.")
    print("Current Chat History:", chat_history.messages)
    print(f"Total Chat History: {len(chat_history.messages)}")
    return chat_history

