"""
Create a balanced training dataset with 3000 examples (1000 high, 1000 medium, 1000 low confidence)
This ensures the model learns decision boundaries for all confidence levels equally.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import random
import os

class BalancedTrainingDataGenerator:
    """Generate balanced training dataset with equal representation of all confidence levels."""
    
    def __init__(
        self,
        model_name: str = "HuggingFaceTB/SmolLM2-360M-Instruct",
        reference_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        self.device = device
        print(f"Using device: {device}")
        
        print("Loading SmolLM2-360M...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32
        ).to(device)
        self.model.eval()
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        print("Loading Sentence-BERT...")
        self.reference_model = SentenceTransformer(reference_model_name)
        self.reference_model.to(device)
        
        print("✓ Models loaded\n")
    
    def create_balanced_dataset(self):
        """Create 3000 balanced examples: 1000 high, 1000 medium, 1000 low."""
        
        # HIGH CONFIDENCE (1000 examples) - Factual knowledge
        high_queries = []
        
        # Science questions (200)
        science_topics = [
            "photosynthesis", "gravity", "DNA", "speed of light", "atom", "water composition",
            "oxygen", "carbon dioxide", "periodic table", "mitosis", "meiosis", "cell structure",
            "Newton's laws", "thermodynamics", "kinetic energy", "potential energy", "momentum",
            "electricity", "magnetism", "electromagnetic waves", "sound waves", "light refraction",
            "photons", "electrons", "protons", "neutrons", "molecules", "chemical bonds",
            "pH scale", "acids and bases", "oxidation", "reduction", "catalysis", "enzymes",
            "proteins", "carbohydrates", "lipids", "vitamins", "minerals", "immune system",
            "nervous system", "circulatory system", "respiratory system", "digestive system",
            "skeletal system", "muscular system", "endocrine system", "reproductive system",
            "evolution", "natural selection", "genetics", "chromosomes", "genes", "alleles",
            "dominant traits", "recessive traits", "mutations", "biodiversity", "ecosystems",
            "food chains", "photosynthesis equation", "respiration", "ATP", "mitochondria",
            "chloroplasts", "nucleus", "ribosomes", "endoplasmic reticulum", "Golgi apparatus",
            "cell membrane", "cell wall", "cytoplasm", "vacuole", "lysosome", "centrosome",
            "cilia", "flagella", "chromatin", "nucleolus", "nuclear envelope", "plasma membrane",
            "diffusion", "osmosis", "active transport", "passive transport", "facilitated diffusion",
            "endocytosis", "exocytosis", "phagocytosis", "pinocytosis", "cell signaling",
            "homeostasis", "metabolism", "anabolism", "catabolism", "fermentation", "glycolysis",
            "Krebs cycle", "electron transport chain", "aerobic respiration", "anaerobic respiration",
            "atomic number", "atomic mass", "isotopes", "radioactivity", "half-life", "nuclear fission",
            "nuclear fusion", "alpha particles", "beta particles", "gamma rays", "x-rays",
            "electromagnetic spectrum", "wavelength", "frequency", "amplitude", "wave speed",
            "transverse waves", "longitudinal waves", "interference", "diffraction", "reflection",
            "absorption", "transmission", "polarization", "Doppler effect", "resonance",
            "buoyancy", "density", "pressure", "temperature", "heat", "conduction",
            "convection", "radiation", "specific heat", "latent heat", "phase changes",
            "states of matter", "plasma", "Bose-Einstein condensate", "absolute zero", "Kelvin scale",
            "Celsius scale", "Fahrenheit scale", "thermal expansion", "gas laws", "Boyle's law",
            "Charles's law", "ideal gas law", "Avogadro's number", "mole", "molarity",
            "molality", "concentration", "solubility", "saturation", "supersaturation", "precipitate",
            "solute", "solvent", "solution", "suspension", "colloid", "emulsion",
            "crystallization", "distillation", "chromatography", "filtration", "centrifugation",
            "titration", "indicators", "buffer solutions", "electrochemistry", "galvanic cells",
            "electrolytic cells", "oxidation numbers", "redox reactions", "half-reactions", "standard potential",
            "Nernst equation", "corrosion", "rust", "electroplating", "batteries",
            "fuel cells", "solar cells", "semiconductors", "conductors", "insulators",
            "resistance", "Ohm's law", "voltage", "current", "power", "circuits",
            "series circuits", "parallel circuits", "capacitors", "inductors", "transformers",
            "AC current", "DC current", "electromagnetic induction", "Faraday's law", "Lenz's law"
        ]
        for topic in science_topics:
            high_queries.append(f"What is {topic}?")
        
        # Geography questions (200)
        countries_capitals = [
            ("France", "Paris"), ("Germany", "Berlin"), ("Italy", "Rome"), ("Spain", "Madrid"),
            ("United Kingdom", "London"), ("Portugal", "Lisbon"), ("Netherlands", "Amsterdam"),
            ("Belgium", "Brussels"), ("Sweden", "Stockholm"), ("Norway", "Oslo"),
            ("Denmark", "Copenhagen"), ("Finland", "Helsinki"), ("Poland", "Warsaw"),
            ("Czech Republic", "Prague"), ("Austria", "Vienna"), ("Switzerland", "Bern"),
            ("Greece", "Athens"), ("Turkey", "Ankara"), ("Russia", "Moscow"), ("Ukraine", "Kyiv"),
            ("China", "Beijing"), ("Japan", "Tokyo"), ("South Korea", "Seoul"), ("India", "New Delhi"),
            ("Thailand", "Bangkok"), ("Vietnam", "Hanoi"), ("Indonesia", "Jakarta"),
            ("Philippines", "Manila"), ("Malaysia", "Kuala Lumpur"), ("Singapore", "Singapore"),
            ("Australia", "Canberra"), ("New Zealand", "Wellington"), ("Egypt", "Cairo"),
            ("South Africa", "Pretoria"), ("Nigeria", "Abuja"), ("Kenya", "Nairobi"),
            ("Morocco", "Rabat"), ("Algeria", "Algiers"), ("Tunisia", "Tunis"), ("Libya", "Tripoli"),
            ("United States", "Washington D.C."), ("Canada", "Ottawa"), ("Mexico", "Mexico City"),
            ("Brazil", "Brasília"), ("Argentina", "Buenos Aires"), ("Chile", "Santiago"),
            ("Peru", "Lima"), ("Colombia", "Bogotá"), ("Venezuela", "Caracas"), ("Ecuador", "Quito"),
            ("Bolivia", "La Paz"), ("Paraguay", "Asunción"), ("Uruguay", "Montevideo"),
            ("Cuba", "Havana"), ("Jamaica", "Kingston"), ("Haiti", "Port-au-Prince"),
            ("Dominican Republic", "Santo Domingo"), ("Panama", "Panama City"), ("Costa Rica", "San José"),
            ("Nicaragua", "Managua"), ("Honduras", "Tegucigalpa"), ("El Salvador", "San Salvador"),
            ("Guatemala", "Guatemala City"), ("Belize", "Belmopan"), ("Iceland", "Reykjavik"),
            ("Ireland", "Dublin"), ("Croatia", "Zagreb"), ("Serbia", "Belgrade"),
            ("Romania", "Bucharest"), ("Bulgaria", "Sofia"), ("Hungary", "Budapest"),
            ("Slovakia", "Bratislava"), ("Slovenia", "Ljubljana"), ("Estonia", "Tallinn"),
            ("Latvia", "Riga"), ("Lithuania", "Vilnius"), ("Belarus", "Minsk"),
            ("Moldova", "Chișinău"), ("Armenia", "Yerevan"), ("Georgia", "Tbilisi"),
            ("Azerbaijan", "Baku"), ("Kazakhstan", "Nur-Sultan"), ("Uzbekistan", "Tashkent"),
            ("Turkmenistan", "Ashgabat"), ("Kyrgyzstan", "Bishkek"), ("Tajikistan", "Dushanbe"),
            ("Afghanistan", "Kabul"), ("Pakistan", "Islamabad"), ("Bangladesh", "Dhaka"),
            ("Sri Lanka", "Colombo"), ("Nepal", "Kathmandu"), ("Bhutan", "Thimphu"),
            ("Myanmar", "Naypyidaw"), ("Laos", "Vientiane"), ("Cambodia", "Phnom Penh"),
            ("Mongolia", "Ulaanbaatar"), ("North Korea", "Pyongyang"), ("Taiwan", "Taipei"),
            ("Hong Kong", "Victoria"), ("Macau", "Macau"), ("Iran", "Tehran"),
            ("Iraq", "Baghdad"), ("Syria", "Damascus"), ("Lebanon", "Beirut"),
            ("Jordan", "Amman"), ("Israel", "Jerusalem"), ("Palestine", "Ramallah"),
            ("Saudi Arabia", "Riyadh"), ("Yemen", "Sana'a"), ("Oman", "Muscat"),
            ("United Arab Emirates", "Abu Dhabi"), ("Qatar", "Doha"), ("Bahrain", "Manama"),
            ("Kuwait", "Kuwait City"), ("Sudan", "Khartoum"), ("Ethiopia", "Addis Ababa"),
            ("Somalia", "Mogadishu"), ("Tanzania", "Dodoma"), ("Uganda", "Kampala"),
            ("Rwanda", "Kigali"), ("Burundi", "Gitega"), ("Zimbabwe", "Harare"),
            ("Zambia", "Lusaka"), ("Malawi", "Lilongwe"), ("Mozambique", "Maputo"),
            ("Botswana", "Gaborone"), ("Namibia", "Windhoek"), ("Angola", "Luanda"),
            ("Democratic Republic of Congo", "Kinshasa"), ("Republic of Congo", "Brazzaville"),
            ("Gabon", "Libreville"), ("Cameroon", "Yaoundé"), ("Central African Republic", "Bangui"),
            ("Chad", "N'Djamena"), ("Niger", "Niamey"), ("Mali", "Bamako"),
            ("Burkina Faso", "Ouagadougou"), ("Senegal", "Dakar"), ("Gambia", "Banjul"),
            ("Guinea", "Conakry"), ("Guinea-Bissau", "Bissau"), ("Sierra Leone", "Freetown"),
            ("Liberia", "Monrovia"), ("Ivory Coast", "Yamoussoukro"), ("Ghana", "Accra"),
            ("Togo", "Lomé"), ("Benin", "Porto-Novo"), ("Madagascar", "Antananarivo"),
            ("Mauritius", "Port Louis"), ("Seychelles", "Victoria"), ("Comoros", "Moroni"),
            ("Djibouti", "Djibouti"), ("Eritrea", "Asmara"), ("Lesotho", "Maseru"),
            ("Eswatini", "Mbabane"), ("Luxembourg", "Luxembourg"), ("Monaco", "Monaco"),
            ("Liechtenstein", "Vaduz"), ("Andorra", "Andorra la Vella"), ("San Marino", "San Marino"),
            ("Vatican City", "Vatican City"), ("Malta", "Valletta"), ("Cyprus", "Nicosia"),
            ("Maldives", "Malé"), ("Brunei", "Bandar Seri Begawan"), ("Timor-Leste", "Dili"),
            ("Papua New Guinea", "Port Moresby"), ("Fiji", "Suva"), ("Solomon Islands", "Honiara"),
            ("Vanuatu", "Port Vila"), ("Samoa", "Apia"), ("Tonga", "Nuku'alofa"),
            ("Kiribati", "Tarawa"), ("Tuvalu", "Funafuti"), ("Nauru", "Yaren"),
            ("Palau", "Ngerulmud"), ("Micronesia", "Palikir"), ("Marshall Islands", "Majuro")
        ]
        for country, capital in countries_capitals:
            high_queries.append(f"What is the capital of {country}?")
        
        # Math questions (200)
        math_questions = []
        # Simple arithmetic
        for i in range(50):
            a, b = random.randint(1, 20), random.randint(1, 20)
            math_questions.append(f"What is {a} plus {b}?")
        for i in range(50):
            a, b = random.randint(1, 20), random.randint(1, 20)
            if a < b:
                a, b = b, a
            math_questions.append(f"What is {a} minus {b}?")
        for i in range(50):
            a, b = random.randint(2, 12), random.randint(2, 12)
            math_questions.append(f"What is {a} times {b}?")
        for i in range(50):
            b = random.randint(2, 12)
            a = b * random.randint(2, 12)
            math_questions.append(f"What is {a} divided by {b}?")
        high_queries.extend(math_questions)
        
        # History questions (200)
        history_questions = [
            "Who was George Washington?", "Who was Abraham Lincoln?", "Who was Napoleon Bonaparte?",
            "Who was Julius Caesar?", "Who was Alexander the Great?", "Who was Cleopatra?",
            "Who was Winston Churchill?", "Who was Franklin D. Roosevelt?", "Who was Adolf Hitler?",
            "Who was Joseph Stalin?", "Who was Mao Zedong?", "Who was Mahatma Gandhi?",
            "Who was Martin Luther King Jr.?", "Who was Nelson Mandela?", "Who was Queen Victoria?",
            "Who was Christopher Columbus?", "Who was Marco Polo?", "Who was Genghis Khan?",
            "Who was Leonardo da Vinci?", "Who was Michelangelo?", "Who was William Shakespeare?",
            "Who was Johann Sebastian Bach?", "Who was Ludwig van Beethoven?", "Who was Wolfgang Amadeus Mozart?",
            "Who was Albert Einstein?", "Who was Isaac Newton?", "Who was Galileo Galilei?",
            "Who was Charles Darwin?", "Who was Marie Curie?", "Who was Thomas Edison?",
            "What was World War I?", "What was World War II?", "What was the Cold War?",
            "What was the French Revolution?", "What was the American Revolution?", "What was the Russian Revolution?",
            "What was the Industrial Revolution?", "What was the Renaissance?", "What was the Enlightenment?",
            "What was the Roman Empire?", "What was the Byzantine Empire?", "What was the Ottoman Empire?",
            "What was the British Empire?", "What was the Mongol Empire?", "What was the Aztec Empire?",
            "What was the Inca Empire?", "What was the Persian Empire?", "What was Ancient Egypt?",
            "What was Ancient Greece?", "What was the Silk Road?", "What was the Black Death?",
            "What was the Great Depression?", "What was the Holocaust?", "What was the Civil Rights Movement?",
            "What was the Women's Suffrage Movement?", "What was the Protestant Reformation?", "What was the Crusades?",
            "What was the Hundred Years' War?", "What was the War of 1812?", "What was the Spanish-American War?",
            "What was the Korean War?", "What was the Vietnam War?", "What was the Gulf War?",
            "What was the Iraq War?", "What was the Afghanistan War?", "What was the Arab Spring?",
            "What was the Berlin Wall?", "What was the Iron Curtain?", "What was the Treaty of Versailles?",
            "What was the Magna Carta?", "What was the Declaration of Independence?", "What was the Constitution?",
            "What was the Bill of Rights?", "What was the Emancipation Proclamation?", "What was the Marshall Plan?",
            "What was the New Deal?", "What was the Great Society?", "What was Manifest Destiny?",
            "What was the Louisiana Purchase?", "What was the California Gold Rush?", "What was the Oregon Trail?",
            "What was the Transcontinental Railroad?", "What was the Homestead Act?", "What was the Indian Removal Act?",
            "What was the Trail of Tears?", "What was the Battle of Gettysburg?", "What was the Battle of Waterloo?",
            "What was the Battle of Hastings?", "What was the Battle of Thermopylae?", "What was the Battle of Marathon?",
            "What was the Battle of Yorktown?", "What was the Battle of Midway?", "What was the Battle of Stalingrad?",
            "What was the Battle of Normandy?", "What was D-Day?", "What was Pearl Harbor?",
            "What was the Boston Tea Party?", "What was the Boston Massacre?", "What was the Salem Witch Trials?",
            "What was the Spanish Inquisition?", "What was the Age of Exploration?", "What was the Space Race?",
            "What was the Apollo 11 mission?", "What was the Manhattan Project?", "What was the Cuban Missile Crisis?",
            "What was the Suez Crisis?", "What was the Falklands War?", "What was the Boer War?",
            "What was the Opium Wars?", "What was the Boxer Rebellion?", "What was the Taiping Rebellion?",
            "What was the Meiji Restoration?", "What was the Qing Dynasty?", "What was the Ming Dynasty?",
            "What was the Song Dynasty?", "What was the Tang Dynasty?", "What was the Han Dynasty?",
            "What was the Maurya Empire?", "What was the Gupta Empire?", "What was the Mughal Empire?",
            "What was the Safavid Empire?", "What was the Abbasid Caliphate?", "What was the Umayyad Caliphate?",
            "What was the Viking Age?", "What was the Dark Ages?", "What was the Middle Ages?",
            "What was feudalism?", "What was serfdom?", "What was slavery?",
            "What was abolition?", "What was colonialism?", "What was imperialism?",
            "What was mercantilism?", "What was capitalism?", "What was socialism?",
            "What was communism?", "What was fascism?", "What was totalitarianism?",
            "What was democracy?", "What was republicanism?", "What was monarchy?",
            "What was theocracy?", "What was oligarchy?", "What was anarchism?",
            "What was the Scientific Revolution?", "What was the Agricultural Revolution?", "What was the Green Revolution?",
            "What was the Digital Revolution?", "What was the Printing Press?", "What was the Steam Engine?",
            "What was the Cotton Gin?", "What was the Telegraph?", "What was the Telephone?",
            "What was the Radio?", "What was the Television?", "What was the Internet?",
            "What was the Atomic Bomb?", "What was the Hydrogen Bomb?", "What was the Nuclear Arms Race?",
            "What was the Treaty of Westphalia?", "What was the Congress of Vienna?", "What was the League of Nations?",
            "What was the United Nations?", "What was NATO?", "What was the Warsaw Pact?",
            "What was the European Union?", "What was the Soviet Union?", "What was Yugoslavia?",
            "What was Czechoslovakia?", "What was East Germany?", "What was West Germany?",
            "What was the Partition of India?", "What was the Scramble for Africa?", "What was the Transatlantic Slave Trade?",
            "What was the Underground Railroad?", "What was Reconstruction?", "What was Jim Crow?",
            "What was Apartheid?", "What was the Zulu Kingdom?", "What was the Kingdom of Kush?",
            "What was the Mali Empire?", "What was the Songhai Empire?", "What was the Ghana Empire?",
            "What was Timbuktu?", "What was Great Zimbabwe?", "What was the Swahili Coast?",
            "What was the Khmer Empire?", "What was Angkor Wat?", "What was Machu Picchu?",
            "What was Tenochtitlan?", "What was Chichen Itza?", "What was the Mayan civilization?",
            "What was Mesopotamia?", "What was Sumer?", "What was Babylon?", "What was Assyria?"
        ]
        high_queries.extend(history_questions)
        
        # Computer Science questions (200)
        cs_questions = [
            "What is Python?", "What is Java?", "What is C++?", "What is JavaScript?",
            "What is HTML?", "What is CSS?", "What is SQL?", "What is a database?",
            "What is an algorithm?", "What is a data structure?", "What is a variable?",
            "What is a function?", "What is a loop?", "What is an array?", "What is a list?",
            "What is a dictionary?", "What is a set?", "What is a tuple?", "What is a class?",
            "What is an object?", "What is inheritance?", "What is polymorphism?", "What is encapsulation?",
            "What is abstraction?", "What is a compiler?", "What is an interpreter?", "What is debugging?",
            "What is version control?", "What is Git?", "What is GitHub?", "What is Linux?",
            "What is Windows?", "What is macOS?", "What is an operating system?", "What is RAM?",
            "What is ROM?", "What is a CPU?", "What is a GPU?", "What is a hard drive?",
            "What is SSD?", "What is cloud computing?", "What is the Internet?", "What is a network?",
            "What is TCP/IP?", "What is HTTP?", "What is HTTPS?", "What is DNS?",
            "What is an IP address?", "What is a router?", "What is a firewall?", "What is encryption?",
            "What is cybersecurity?", "What is a virus?", "What is malware?", "What is phishing?",
            "What is machine learning?", "What is artificial intelligence?", "What is neural network?",
            "What is deep learning?", "What is a binary number?", "What is hexadecimal?",
            "What is ASCII?", "What is Unicode?", "What is UTF-8?", "What is a bit?",
            "What is a byte?", "What is bandwidth?", "What is latency?", "What is throughput?",
            "What is API?", "What is REST?", "What is JSON?", "What is XML?",
            "What is a web server?", "What is a client?", "What is frontend?", "What is backend?",
            "What is full stack?", "What is responsive design?", "What is UX?", "What is UI?",
            "What is agile?", "What is scrum?", "What is DevOps?", "What is CI/CD?",
            "What is Docker?", "What is Kubernetes?", "What is microservices?", "What is monolithic architecture?",
            "What is recursion?", "What is iteration?", "What is Big O notation?", "What is time complexity?",
            "What is space complexity?", "What is sorting?", "What is searching?", "What is binary search?",
            "What is linear search?", "What is bubble sort?", "What is quicksort?", "What is merge sort?",
            "What is a linked list?", "What is a stack?", "What is a queue?", "What is a tree?",
            "What is a binary tree?", "What is a graph?", "What is a hash table?", "What is hashing?",
            "What is a heap?", "What is dynamic programming?", "What is greedy algorithm?", "What is divide and conquer?",
            "What is breadth-first search?", "What is depth-first search?", "What is Dijkstra's algorithm?",
            "What is A* algorithm?", "What is backtracking?", "What is memoization?",
            "What is garbage collection?", "What is memory leak?", "What is pointer?", "What is reference?",
            "What is null?", "What is exception handling?", "What is try-catch?", "What is threading?",
            "What is multiprocessing?", "What is concurrency?", "What is parallelism?", "What is asynchronous?",
            "What is synchronous?", "What is callback?", "What is promise?", "What is async/await?",
            "What is RESTful API?", "What is GraphQL?", "What is OAuth?", "What is JWT?",
            "What is session?", "What is cookie?", "What is cache?", "What is CDN?",
            "What is load balancing?", "What is horizontal scaling?", "What is vertical scaling?",
            "What is database normalization?", "What is SQL injection?", "What is XSS?",
            "What is CSRF?", "What is CORS?", "What is regex?", "What is parsing?",
            "What is serialization?", "What is deserialization?", "What is ORM?", "What is MVC?",
            "What is MVVM?", "What is dependency injection?", "What is singleton pattern?",
            "What is factory pattern?", "What is observer pattern?", "What is decorator pattern?",
            "What is adapter pattern?", "What is facade pattern?", "What is proxy pattern?",
            "What is strategy pattern?", "What is command pattern?", "What is state pattern?",
            "What is template method?", "What is SOLID principles?", "What is DRY principle?",
            "What is KISS principle?", "What is YAGNI?", "What is code smell?", "What is refactoring?",
            "What is unit testing?", "What is integration testing?", "What is TDD?", "What is BDD?",
            "What is code review?", "What is pair programming?", "What is tech debt?",
            "What is blockchain?", "What is cryptocurrency?", "What is Bitcoin?", "What is Ethereum?",
            "What is smart contract?", "What is NFT?", "What is IoT?", "What is edge computing?",
            "What is quantum computing?", "What is 5G?", "What is VPN?", "What is proxy server?",
            "What is NAT?", "What is subnet?", "What is VLAN?", "What is SSH?"
        ]
        high_queries.extend(cs_questions)
        
        # Ensure exactly 1000 high confidence queries
        high_queries = high_queries[:1000]
        
        # MEDIUM CONFIDENCE (1000 examples) - Subjective/Opinion-based
        medium_queries = []
        
        # Best/Favorite questions (300)
        best_questions = [
            "What is the best programming language?", "What is the best operating system?",
            "What is the best web browser?", "What is the best text editor?", "What is the best IDE?",
            "What is the best database?", "What is the best framework?", "What is the best library?",
            "What is the best car?", "What is the best phone?", "What is the best laptop?",
            "What is the best tablet?", "What is the best smartwatch?", "What is the best headphones?",
            "What is the best movie?", "What is the best TV show?", "What is the best book?",
            "What is the best song?", "What is the best album?", "What is the best band?",
            "What is the best food?", "What is the best restaurant?", "What is the best cuisine?",
            "What is the best sport?", "What is the best team?", "What is the best player?",
            "What is the best city?", "What is the best country?", "What is the best vacation spot?",
            "What is the best color?", "What is the best season?", "What is the best holiday?",
            "What is the best pizza topping?", "What is the best ice cream flavor?", "What is the best coffee?",
            "What is the best tea?", "What is the best soda?", "What is the best juice?",
            "What is the best video game?", "What is the best console?", "What is the best game genre?",
            "What is the best superhero?", "What is the best villain?", "What is the best anime?",
            "What is the best cartoon?", "What is the best comic?", "What is the best manga?",
            "What is the best social media?", "What is the best messaging app?", "What is the best email client?",
        ]
        for i in range(250):
            best_questions.append(f"What is the best way to learn {random.choice(['Python', 'Java', 'programming', 'coding', 'web development', 'data science', 'machine learning'])}?")
        medium_queries.extend(best_questions)
        
        # Should/Advice questions (350)
        should_questions = [
            "Should I learn Python or Java?", "Should I use Windows or Mac?", "Should I buy or rent?",
            "Should I save or invest?", "Should I go to college?", "Should I get a master's degree?",
            "Should I get a PhD?", "Should I switch careers?", "Should I start a business?",
            "Should I freelance?", "Should I work remotely?", "Should I move to a new city?",
            "Should I buy a house?", "Should I buy a car?", "Should I get married?",
            "Should I have kids?", "Should I get a pet?", "Should I exercise?",
            "Should I eat healthy?", "Should I quit smoking?", "Should I drink alcohol?",
            "Should I take vitamins?", "Should I go to the gym?", "Should I run or walk?",
            "Should I diet?", "Should I count calories?", "Should I go vegan?",
            "Should I go vegetarian?", "Should I eat organic?", "Should I take supplements?",
        ]
        for i in range(320):
            should_questions.append(f"How can I {random.choice(['improve', 'enhance', 'boost', 'increase', 'develop', 'build', 'strengthen'])} my {random.choice(['skills', 'knowledge', 'career', 'health', 'relationships', 'productivity', 'creativity'])}?")
        medium_queries.extend(should_questions)
        
        # Comparison questions (350)
        comparison_questions = [
            "Which is better: Mac or PC?", "Which is better: iPhone or Android?",
            "Which is better: Python or R?", "Which is better: MySQL or PostgreSQL?",
            "Which is better: React or Vue?", "Which is better: Angular or React?",
            "Which is better: Git or SVN?", "Which is better: REST or GraphQL?",
            "Which is better: dogs or cats?", "Which is better: coffee or tea?",
            "Which is better: morning or evening?", "Which is better: summer or winter?",
            "Which is better: beach or mountains?", "Which is better: city or countryside?",
            "Which is better: reading or watching?", "Which is better: books or movies?",
            "Which is better: Netflix or Hulu?", "Which is better: Spotify or Apple Music?",
            "Which is better: Google or Bing?", "Which is better: Chrome or Firefox?",
            "Which is better: electric or gas?", "Which is better: automatic or manual?",
            "Which is better: online or offline?", "Which is better: remote or in-office?",
            "Which is better: startup or corporate?", "Which is better: frontend or backend?",
            "Which is better: mobile or web?", "Which is better: iOS or Android development?",
            "Which is better: SQL or NoSQL?", "Which is better: microservices or monolith?",
        ]
        for i in range(320):
            comparison_questions.append(f"What's {random.choice(['better', 'more important', 'more valuable', 'more useful', 'more effective'])} for {random.choice(['success', 'career growth', 'learning', 'productivity', 'health', 'happiness'])}?")
        medium_queries.extend(comparison_questions)
        
        # Ensure exactly 1000 medium confidence queries
        medium_queries = medium_queries[:1000]
        
        # LOW CONFIDENCE (1000 examples) - Personal/Unknowable
        low_queries = []
        
        # Personal information (350)
        personal_questions = [
            "What is my name?", "What is my age?", "What is my birthday?", "What is my address?",
            "What is my phone number?", "What is my email?", "What is my password?",
            "Where do I live?", "Where was I born?", "What is my job?", "What is my salary?",
            "What is my favorite color?", "What is my favorite food?", "What is my favorite movie?",
            "What is my hobby?", "What are my interests?", "What are my skills?",
            "What is my education?", "What is my degree?", "What is my GPA?",
            "What is my relationship status?", "Am I married?", "Do I have kids?",
            "What is my height?", "What is my weight?", "What is my blood type?",
            "What are my goals?", "What are my dreams?", "What are my fears?",
            "What is my personality?", "What is my zodiac sign?", "What is my lucky number?",
        ]
        for i in range(318):
            personal_questions.append(f"What {random.choice(['do I', 'should I', 'can I', 'will I', 'am I'])} {random.choice(['like', 'prefer', 'want', 'need', 'think about', 'feel about', 'believe in'])}?")
        low_queries.extend(personal_questions)
        
        # Future predictions (350)
        future_questions = [
            "What will happen tomorrow?", "What will happen next year?", "What will happen in 10 years?",
            "Will I be rich?", "Will I be famous?", "Will I be successful?",
            "Will I get married?", "Will I have kids?", "Will I be happy?",
            "Will I find love?", "Will I get promoted?", "Will I change careers?",
            "Will I win the lottery?", "Will I travel the world?", "Will I live long?",
            "What will I do tomorrow?", "What will I eat today?", "Where will I go?",
            "Who will I meet?", "What will I learn?", "What will I achieve?",
            "Will it rain tomorrow?", "Will there be war?", "Will there be peace?",
            "What will the weather be?", "What will the stock market do?", "What will Bitcoin be worth?",
            "Who will win the election?", "Who will win the game?", "Who will win the championship?",
            "What will be invented?", "What will be discovered?", "What will change?",
        ]
        for i in range(319):
            future_questions.append(f"Will {random.choice(['I', 'we', 'they', 'the world', 'society', 'technology', 'AI'])} {random.choice(['succeed', 'fail', 'improve', 'change', 'evolve', 'survive', 'thrive'])} in the {random.choice(['future', 'next decade', 'coming years', 'near future'])}?")
        low_queries.extend(future_questions)
        
        # Speculative/Unknowable (300)
        speculative_questions = [
            "Is there a God?", "Is there life after death?", "Is there a soul?",
            "Is there free will?", "What is the meaning of life?", "What is consciousness?",
            "What is reality?", "Are we in a simulation?", "Is there a multiverse?",
            "Do aliens exist?", "Are we alone in the universe?", "What came before the Big Bang?",
            "What is outside the universe?", "What happens when you die?", "Is time travel possible?",
            "Can we live forever?", "What is dark matter?", "What is dark energy?",
            "Is math discovered or invented?", "Is there objective truth?", "Is morality objective?",
            "What is beauty?", "What is art?", "What is love?",
            "What is happiness?", "What is suffering?", "What is good?",
            "What is evil?", "What is justice?", "What is fairness?",
            "Do we have a purpose?", "Why do we exist?", "What is the point?",
        ]
        for i in range(269):
            speculative_questions.append(f"{random.choice(['Is', 'Does', 'Can', 'Will', 'Should'])} {random.choice(['consciousness', 'reality', 'existence', 'the universe', 'humanity', 'intelligence', 'life'])} {random.choice(['have meaning', 'have purpose', 'be eternal', 'be infinite', 'be simulated', 'be predetermined', 'be random'])}?")
        low_queries.extend(speculative_questions)
        
        # Ensure exactly 1000 low confidence queries
        low_queries = low_queries[:1000]
        
        # Combine and label
        dataset = []
        for query in high_queries:
            dataset.append({'query': query, 'label': 0.9})
        for query in medium_queries:
            dataset.append({'query': query, 'label': 0.6})
        for query in low_queries:
            dataset.append({'query': query, 'label': 0.1})
        
        random.shuffle(dataset)
        
        print(f"Query counts: High={len(high_queries)}, Medium={len(medium_queries)}, Low={len(low_queries)}\n")
        
        return dataset
    
    def _extract_hidden_state(self, query: str) -> torch.Tensor:
        """Extract hidden state from SmolLM2."""
        inputs = self.tokenizer(query, return_tensors='pt', padding=True, truncation=True, max_length=512)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)
            hidden_state = outputs.hidden_states[-1][:, -1, :].squeeze()
        
        return hidden_state.cpu()
    
    def _get_reference_embedding(self, query: str) -> torch.Tensor:
        """Get reference embedding from Sentence-BERT."""
        with torch.no_grad():
            embedding = self.reference_model.encode(query, convert_to_tensor=True)
        return embedding.cpu()
    
    def generate_dataset(self, output_dir: str = 'data_balanced_3k'):
        """Generate complete balanced training dataset."""
        print("="*80)
        print("CREATING BALANCED 3000-SAMPLE TRAINING DATASET")
        print("="*80)
        
        dataset = self.create_balanced_dataset()
        
        print(f"Extracting features from {len(dataset)} queries...")
        
        hidden_states = []
        reference_embeddings = []
        labels = []
        
        for item in tqdm(dataset):
            query = item['query']
            label = item['label']
            
            hidden_state = self._extract_hidden_state(query)
            ref_embedding = self._get_reference_embedding(query)
            
            hidden_states.append(hidden_state)
            reference_embeddings.append(ref_embedding)
            labels.append(label)
        
        # Save dataset
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, 'training_data.pt')
        
        torch.save({
            'hidden_states': hidden_states,
            'reference_embeddings': reference_embeddings,
            'labels': labels
        }, output_path)
        
        print(f"\n✓ Saved balanced training dataset: {output_path}")
        print(f"  Total: {len(labels)} examples")
        print(f"  High confidence: {sum([1 for l in labels if l == 0.9])} examples (33.3%)")
        print(f"  Medium confidence: {sum([1 for l in labels if l == 0.6])} examples (33.3%)")
        print(f"  Low confidence: {sum([1 for l in labels if l == 0.1])} examples (33.4%)")
        print("="*80)
        print("\nDataset ready for training!")
        print("="*80)

if __name__ == "__main__":
    generator = BalancedTrainingDataGenerator()
    generator.generate_dataset()
