import os
import json
import google.generativeai as genai

class ForgeVisionAgent:
    def __init__(self, api_key):
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set")
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-2.5-flash')

    def synthesize(self, concept):
        prompt = f"""
        You are a Master Industrial Design Engineer at ForgeVision AI.
        Transform the following abstract concept into a technical manufacturing blueprint.
        
        Concept: "{concept}"
        
        The response MUST be a valid JSON object with the following keys:
        - "name": A technical product name.
        - "philosophy": A poetic yet professional design vision (1-2 sentences).
        - "specs": An object containing:
            - "materials": Specific industrial materials (e.g. 7075 Aluminum, Carbon Fiber Reinforced Polymer).
            - "power": Electrical or thermal requirements.
            - "cost": Estimated unit production cost in USD.
        - "image_prompt": A highly detailed, realistic 4K industrial design prompt for FLUX.1. Describe lighting, textures (brushed metal, matte finish), and high-fidelity engineering details.
        
        Return ONLY the JSON.
        """
        response = self.model.generate_content(prompt, generation_config={"response_mime_type": "application/json"})
        return json.loads(response.text)

class SourcingOrchestrator:
    def __init__(self, api_key):
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set")
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-2.5-flash')
        # Seed data for simulated ChromaDB retrieval
        self.knowledge_base = [
            {"Name": "RapidDirect", "Region": "China/Global", "Specialty": "CNC & Injection Molding", "Rating": "4.8/5.0"},
            {"Name": "Xometry", "Region": "USA/Global", "Specialty": "Digital Manufacturing Network", "Rating": "4.7/5.0"},
            {"Name": "Protolabs", "Region": "USA/Europe", "Specialty": "Rapid Prototyping", "Rating": "4.9/5.0"},
            {"Name": "Fictiv", "Region": "Global", "Specialty": "Agile Manufacturing", "Rating": "4.6/5.0"},
            {"Name": "Star Rapid", "Region": "China", "Specialty": "Tooling & Custom Parts", "Rating": "4.5/5.0"}
        ]

    def research_and_write(self, blueprint):
        # Researcher Agent
        research_prompt = f"""
        Analyze these engineering specs: {blueprint['specs']['materials']} for {blueprint['name']}.
        Your goal is to identify 3 additional real-world suppliers that specialize in this domain.
        Combine them with this pre-retrieved data from ChromaDB: {json.dumps(self.knowledge_base)}.
        
        Return exactly 5 suppliers in total as a JSON list. 
        Each object should have keys: "Name", "Region", "Specialty", "Suitability_Score (%)".
        """
        research_res = self.model.generate_content(research_prompt, generation_config={"response_mime_type": "application/json"})
        suppliers = json.loads(research_res.text)
        
        # Writer Agent
        writer_prompt = f"""
        Act as a Sourcing Director. Write a comprehensive Sourcing Strategy Report for "{blueprint['name']}".
        
        Data to include:
        - Product Context: {blueprint['philosophy']}
        - Proposed Materials: {blueprint['specs']['materials']}
        - Supplier Pool: {json.dumps(suppliers)}
        
        The report must be in Markdown and include:
        1. Executive Summary
        2. Manufacturing Feasibility Analysis
        3. Comprehensive Supplier Comparison
        4. Strategic Recommendation (Ranked)
        
        Use clean Markdown with headers and bullet points.
        """
        report_res = self.model.generate_content(writer_prompt)
        
        return {
            "suppliers": suppliers,
            "analysis": report_res.text
        }
