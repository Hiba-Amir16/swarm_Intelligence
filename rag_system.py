import re
import numpy as np

# Default mission manuals and sector layout parameters
DEFAULT_DOCUMENTS = [
    {
        "id": "doc_north",
        "text": "Northern Sector: Target coordinate is located at [85.0, 85.0] in 2D, or [85.0, 85.0, 60.0] in 3D. Maximum speed limit is 2.2. Safety warning: Red zone obstacle sits at [50.0, 50.0] and must be avoided. The sector is characterized by high wind corridors, requiring cohesive flight.",
        "metadata": {"sector": "north", "type": "mission_guide"}
    },
    {
        "id": "doc_south",
        "text": "Southern Sector: Target coordinate is located at [15.0, 15.0] in 2D, or [15.0, 15.0, 20.0] in 3D. Maximum speed limit is 1.4. This is a low-wind, battery-saving patrol area. Keep cohesion moderate.",
        "metadata": {"sector": "south", "type": "mission_guide"}
    },
    {
        "id": "doc_east",
        "text": "Eastern Sector: Target coordinate is located at [85.0, 20.0] in 2D, or [85.0, 20.0, 40.0] in 3D. Maximum speed limit is 2.5. Flight path features clear terrain but requires avoiding a blue zone obstacle at [30.0, 70.0].",
        "metadata": {"sector": "east", "type": "mission_guide"}
    },
    {
        "id": "doc_red_zone",
        "text": "Obstacle Warning: Red Zone communication tower is located at x: 45 to 55, y: 45 to 55, z: 0 to 60. Drones must avoid this boundary. Obstacle dimensions are: x: 45, y: 45, width: 10, height: 10, depth: 60.",
        "metadata": {"sector": "north", "type": "obstacle_details"}
    },
    {
        "id": "doc_blue_zone",
        "text": "Obstacle Warning: Blue Zone warehouse building is located at x: 25 to 35, y: 65 to 75, z: 0 to 30. Obstacle dimensions are: x: 25, y: 65, width: 10, height: 10, depth: 30.",
        "metadata": {"sector": "east", "type": "obstacle_details"}
    },
    {
        "id": "doc_general_safety",
        "text": "Swarm Flight Safety Regulations: Default swarm size is 20 drones. Drones should maintain a separation distance of at least 8.0 units. Speed limits must not exceed 3.0 units. Obstacle repulsion should be weighted highly (above 0.3) for safe operations.",
        "metadata": {"sector": "all", "type": "safety_regulation"}
    }
]

class LightweightVectorStore:
    """A zero-dependency NumPy TF-IDF similarity vector search fallback."""
    def __init__(self):
        self.documents = []
        self.vocabulary = []
        self.idf = {}

    def add_documents(self, docs):
        self.documents = docs
        all_words = []
        for doc in docs:
            words = self._tokenize(doc["text"])
            all_words.extend(words)
        self.vocabulary = list(set(all_words))
        
        num_docs = len(docs)
        for word in self.vocabulary:
            doc_count = sum(1 for doc in docs if word in self._tokenize(doc["text"]))
            self.idf[word] = np.log((1 + num_docs) / (1 + doc_count)) + 1.0

    def _tokenize(self, text):
        return re.findall(r'\b\w+\b', text.lower())

    def _get_tf_idf_vector(self, text):
        words = self._tokenize(text)
        vector = np.zeros(len(self.vocabulary))
        if not words:
            return vector
        
        word_counts = {}
        for w in words:
            word_counts[w] = word_counts.get(w, 0) + 1
        
        for i, word in enumerate(self.vocabulary):
            if word in word_counts:
                tf = word_counts[word] / len(words)
                vector[i] = tf * self.idf.get(word, 0.0)
                
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return vector

    def search(self, query, top_k=2):
        if not self.documents:
            return []
        query_vec = self._get_tf_idf_vector(query)
        scores = []
        for doc in self.documents:
            doc_vec = self._get_tf_idf_vector(doc["text"])
            similarity = np.dot(query_vec, doc_vec)
            scores.append((doc, similarity))
        
        scores.sort(key=lambda x: x[1], reverse=True)
        return [item[0] for item in scores[:top_k]]

class SwarmRAGSystem:
    def __init__(self):
        self.fallback_db = LightweightVectorStore()
        self.fallback_db.add_documents(DEFAULT_DOCUMENTS)
        self.chroma_client = None
        self.chroma_collection = None
        self.use_chromadb = False
        
        # Try initializing ChromaDB
        try:
            import chromadb
            # Initialize ephemerally/locally to avoid filesystem lock issues
            self.chroma_client = chromadb.Client()
            self.chroma_collection = self.chroma_client.create_collection(name="drone_swarm_docs")
            
            # Index documents
            self.chroma_collection.add(
                documents=[doc["text"] for doc in DEFAULT_DOCUMENTS],
                metadatas=[doc["metadata"] for doc in DEFAULT_DOCUMENTS],
                ids=[doc["id"] for doc in DEFAULT_DOCUMENTS]
            )
            self.use_chromadb = True
            print("ChromaDB initialized and populated successfully.")
        except Exception as e:
            print(f"Using local lightweight vector store. (ChromaDB not fully configured or missing: {e})")

    def retrieve_context(self, query, top_k=2):
        """Retrieve relevant mission logs and guidelines based on query."""
        if self.use_chromadb and self.chroma_collection:
            try:
                results = self.chroma_collection.query(
                    query_texts=[query],
                    n_results=top_k
                )
                retrieved = []
                if results and 'documents' in results and results['documents']:
                    docs = results['documents'][0]
                    metadatas = results['metadatas'][0] if 'metadatas' in results else [{}] * len(docs)
                    ids = results['ids'][0] if 'ids' in results else [str(i) for i in range(len(docs))]
                    for doc, meta, doc_id in zip(docs, metadatas, ids):
                        retrieved.append({
                            "id": doc_id,
                            "text": doc,
                            "metadata": meta
                        })
                return retrieved
            except Exception as e:
                print(f"ChromaDB query failed: {e}. Falling back to TF-IDF vector search.")
                
        return self.fallback_db.search(query, top_k=top_k)

    def parse_command_rule_based(self, command, context_docs):
        """Rule-based parsing fallback using regex and keywords."""
        command_lower = command.lower()
        
        # 1. Determine dimension: default 2D, check for 3D indicators
        dim = 2
        if any(word in command_lower for word in ["3d", "3-d", "altitude", "height", "vertical", "z-axis", "voxel", "3d simulation"]):
            dim = 3
            
        # 2. Number of drones
        num_drones = 20
        drones_match = re.search(r'(\d+)\s*(?:drone|agent|quadcopter)', command_lower)
        if drones_match:
            num_drones = int(drones_match.group(1))
            
        # 3. Targets and Sector settings (from context search)
        target = [50.0, 50.0] if dim == 2 else [50.0, 50.0, 30.0]
        speed_limit = 2.0
        active_obstacles = []
        
        # Identify the sector
        sector = None
        if "north" in command_lower:
            sector = "north"
        elif "south" in command_lower:
            sector = "south"
        elif "east" in command_lower:
            sector = "east"
            
        if not sector:
            # Check context text for matching sector
            for doc in context_docs:
                t = doc["text"].lower()
                if "northern" in t or "north" in t:
                    sector = "north"
                    break
                elif "southern" in t or "south" in t:
                    sector = "south"
                    break
                elif "eastern" in t or "east" in t:
                    sector = "east"
                    break
                    
        # Apply defaults based on sector
        if sector == "north":
            target = [85.0, 85.0] if dim == 2 else [85.0, 85.0, 60.0]
            speed_limit = 2.2
            active_obstacles.append({
                "x": 45.0, "y": 45.0, "width": 10.0, "height": 10.0,
                "z": 0.0, "depth": 60.0, "label": "Red Zone Tower"
            })
        elif sector == "south":
            target = [15.0, 15.0] if dim == 2 else [15.0, 15.0, 20.0]
            speed_limit = 1.4
        elif sector == "east":
            target = [85.0, 20.0] if dim == 2 else [85.0, 20.0, 40.0]
            speed_limit = 2.5
            active_obstacles.append({
                "x": 25.0, "y": 65.0, "width": 10.0, "height": 10.0,
                "z": 0.0, "depth": 30.0, "label": "Blue Zone Warehouse"
            })
            
        # Parse speed overrides
        speed_match = re.search(r'(?:speed|velocity)\s*(?:of|limit|at)?\s*(\d+(?:\.\d+)?)', command_lower)
        if speed_match:
            speed_limit = float(speed_match.group(1))
            
        # Parse explicit obstacle overrides
        if "red zone" in command_lower:
            if not any(o["label"] == "Red Zone Tower" for o in active_obstacles):
                active_obstacles.append({
                    "x": 45.0, "y": 45.0, "width": 10.0, "height": 10.0,
                    "z": 0.0, "depth": 60.0, "label": "Red Zone Tower"
                })
        if "blue zone" in command_lower:
            if not any(o["label"] == "Blue Zone Warehouse" for o in active_obstacles):
                active_obstacles.append({
                    "x": 25.0, "y": 65.0, "width": 10.0, "height": 10.0,
                    "z": 0.0, "depth": 30.0, "label": "Blue Zone Warehouse"
                })
                
        explanation = f"[Local NLP Rules] Sector: {sector or 'unknown'}. Configured {num_drones} drones at target {target} with speed {speed_limit}. Active obstacles: {[o['label'] for o in active_obstacles]}."
        
        return {
            "num_drones": num_drones,
            "target": target,
            "dimension": dim,
            "speed_limit": speed_limit,
            "obstacles": active_obstacles,
            "explanation": explanation
        }

    def parse_command(self, user_command, groq_api_key=None):
        """Parse natural language command using Groq LLM with a rule-based fallback."""
        context_docs = self.retrieve_context(user_command, top_k=3)
        context_text = "\n\n".join([f"Document {i+1} [{doc['metadata'].get('type', 'general')}]: {doc['text']}" for i, doc in enumerate(context_docs)])
        
        if not groq_api_key:
            parsed = self.parse_command_rule_based(user_command, context_docs)
            return {
                "parameters": parsed,
                "context": context_docs,
                "mode": "Local Rules (No API Key)"
            }
            
        try:
            from groq import Groq
            import json
            
            client = Groq(api_key=groq_api_key)
            
            system_prompt = (
                "You are the AI Command Center for an autonomous drone swarm.\n"
                "Your task is to parse the operator's command and the retrieved contextual manuals to configure the swarm parameters.\n\n"
                "You MUST respond with a valid JSON object ONLY. Do not include any explanations, formatting, markdown, or chat outside the JSON structure.\n\n"
                "The JSON format MUST be exactly:\n"
                "{\n"
                "  \"num_drones\": 20,\n"
                "  \"target\": [85.0, 85.0],\n"
                "  \"dimension\": 2,\n"
                "  \"speed_limit\": 2.2,\n"
                "  \"obstacles\": [\n"
                "    {\n"
                "      \"x\": 45.0,\n"
                "      \"y\": 45.0,\n"
                "      \"width\": 10.0,\n"
                "      \"height\": 10.0,\n"
                "      \"z\": 0.0,\n"
                "      \"depth\": 60.0,\n"
                "      \"label\": \"Red Zone Tower\"\n"
                "    }\n"
                "  ],\n"
                "  \"explanation\": \"Configured 20 drones to scan the northern sector...\"\n"
                "}\n\n"
                "Rules:\n"
                "1. If 3D, altitude, height, vertical, or 3-coordinate targets are mentioned or target coordinates are 3D in the manual, set 'dimension' to 3 and make 'target' a 3-element list [x, y, z].\n"
                "2. Default 'num_drones' is 20. If specified in command, use that.\n"
                "3. If sector manuals contain speed limits, use them. If command specifies speed, use command speed.\n"
                "4. Extract active obstacles from the context documents related to the sector or mentioned in the command."
            )
            
            user_prompt = f"Contextual Manuals:\n{context_text}\n\nOperator Command: {user_command}"
            
            chat_completion = client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                model="llama3-8b-8192",
                temperature=0.0,
                response_format={"type": "json_object"}
            )
            
            response_text = chat_completion.choices[0].message.content
            parsed = json.loads(response_text)
            
            # Validate required fields
            if "num_drones" not in parsed:
                parsed["num_drones"] = 20
            if "target" not in parsed:
                parsed["target"] = [50.0, 50.0]
            if "dimension" not in parsed:
                parsed["dimension"] = len(parsed["target"])
            if "speed_limit" not in parsed:
                parsed["speed_limit"] = 2.0
            if "obstacles" not in parsed:
                parsed["obstacles"] = []
            if "explanation" not in parsed:
                parsed["explanation"] = "Parsed successfully using Groq API."
                
            return {
                "parameters": parsed,
                "context": context_docs,
                "mode": "Groq Llama-3 API"
            }
        except Exception as e:
            print(f"Groq API parsing failed: {e}. Falling back to rule-based parser.")
            parsed = self.parse_command_rule_based(user_command, context_docs)
            return {
                "parameters": parsed,
                "context": context_docs,
                "mode": f"Local Rules Fallback (Groq Error: {str(e)[:50]})"
            }
