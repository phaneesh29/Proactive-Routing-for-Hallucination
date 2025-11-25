"""
Create a balanced test dataset with 1000 examples (333 high, 333 medium, 334 low confidence)
This ensures proper evaluation across all confidence levels.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import random
import os

class BalancedTestDataGenerator:
    """Generate balanced test dataset with equal representation of all confidence levels."""
    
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
        """Create 1000 balanced examples: 333 high, 333 medium, 334 low."""
        
        # HIGH CONFIDENCE (333 examples) - Factual knowledge
        high_queries = [
            # Science (50)
            "What is photosynthesis?", "What is gravity?", "What is DNA?",
            "What is the speed of light?", "What is an atom?", "What is water made of?",
            "What is oxygen?", "What is carbon dioxide?", "What is the periodic table?",
            "What is evolution?", "What is a cell?", "What is the solar system?",
            "What is the water cycle?", "What is energy?", "What is force?",
            "What is velocity?", "What is mass?", "What is density?",
            "What is temperature?", "What is pressure?", "What is electricity?",
            "What is magnetism?", "What is sound?", "What is light?",
            "What is heat?", "What is friction?", "What is momentum?",
            "What is acceleration?", "What is Newton's law?", "What is chemical reaction?",
            "What is an element?", "What is a compound?", "What is a molecule?",
            "What is pH?", "What is an acid?", "What is a base?",
            "What is the human body?", "What is blood?", "What is the heart?",
            "What is the brain?", "What is the nervous system?", "What is respiration?",
            "What is digestion?", "What is circulation?", "What is reproduction?",
            "What is genetics?", "What is a gene?", "What is a chromosome?",
            "What is mitosis?", "What is meiosis?",
            
            # Geography (50)
            "What is the capital of France?", "What is the capital of Germany?",
            "What is the capital of Italy?", "What is the capital of Spain?",
            "What is the capital of Japan?", "What is the capital of China?",
            "What is the capital of India?", "What is the capital of Brazil?",
            "What is the capital of Canada?", "What is the capital of Australia?",
            "What is the largest ocean?", "What is the Pacific Ocean?",
            "What is the Atlantic Ocean?", "What is the Indian Ocean?",
            "What is the Arctic Ocean?", "What is Mount Everest?",
            "What is the Sahara Desert?", "What is the Amazon rainforest?",
            "What is the Nile River?", "What is the Mississippi River?",
            "How many continents are there?", "What are the seven continents?",
            "What is Africa?", "What is Asia?", "What is Europe?",
            "What is North America?", "What is South America?", "What is Antarctica?",
            "What is Australia?", "What is the equator?", "What is latitude?",
            "What is longitude?", "What is the North Pole?", "What is the South Pole?",
            "What is a continent?", "What is an island?", "What is a peninsula?",
            "What is a mountain?", "What is a volcano?", "What is an earthquake?",
            "What is a tsunami?", "What is climate?", "What is weather?",
            "What is the atmosphere?", "What is the troposphere?", "What is the stratosphere?",
            "What is the ozone layer?", "What is precipitation?", "What is evaporation?",
            "What is condensation?",
            
            # Mathematics (50)
            "What is 2 plus 2?", "What is 5 times 5?", "What is 10 divided by 2?",
            "What is 100 minus 50?", "What is the square root of 16?",
            "What is the square root of 25?", "What is the square root of 100?",
            "What is a prime number?", "What is addition?", "What is subtraction?",
            "What is multiplication?", "What is division?", "What is algebra?",
            "What is geometry?", "What is calculus?", "What is trigonometry?",
            "What is a triangle?", "What is a square?", "What is a circle?",
            "What is a rectangle?", "What is a right angle?", "What is an acute angle?",
            "What is an obtuse angle?", "What is pi?", "What is the value of pi?",
            "What is a fraction?", "What is a decimal?", "What is a percentage?",
            "What is a ratio?", "What is proportion?", "What is an equation?",
            "What is a variable?", "What is a constant?", "What is an integer?",
            "What is a whole number?", "What is a natural number?", "What is zero?",
            "What is infinity?", "What is the Pythagorean theorem?",
            "What is the area of a circle?", "What is the circumference?",
            "What is the diameter?", "What is the radius?", "What is volume?",
            "What is perimeter?", "What is probability?", "What is statistics?",
            "What is mean?", "What is median?", "What is mode?", "What is range?",
            
            # History (50)
            "Who was George Washington?", "Who was Abraham Lincoln?",
            "Who was Thomas Jefferson?", "Who was Benjamin Franklin?",
            "Who was Martin Luther King Jr?", "Who was Rosa Parks?",
            "Who was Christopher Columbus?", "Who was Albert Einstein?",
            "Who was Isaac Newton?", "Who was Galileo?", "Who was Leonardo da Vinci?",
            "Who was Michelangelo?", "Who was Shakespeare?", "Who was Mozart?",
            "Who was Beethoven?", "Who was Cleopatra?", "Who was Julius Caesar?",
            "Who was Alexander the Great?", "Who was Napoleon?", "Who was Hitler?",
            "What was World War 1?", "What was World War 2?", "What was the Cold War?",
            "What was the American Revolution?", "What was the French Revolution?",
            "What was the Industrial Revolution?", "What was the Renaissance?",
            "What was ancient Egypt?", "What was ancient Rome?", "What was ancient Greece?",
            "When did World War 2 end?", "When did World War 1 start?",
            "When did Columbus sail?", "When was America discovered?",
            "When did humans land on the moon?", "Who was the first person on the moon?",
            "What was the Apollo 11 mission?", "What was the Space Race?",
            "What was the Great Depression?", "What was the New Deal?",
            "What was the Civil War?", "What was slavery?", "What was abolition?",
            "What was the Emancipation Proclamation?", "What was the Constitution?",
            "What was the Declaration of Independence?", "When did the Titanic sink?",
            "What was the Titanic?", "What was Pearl Harbor?", "What was D-Day?",
            
            # Computer Science (50)
            "What is Python?", "What is Java?", "What is C++?", "What is JavaScript?",
            "What is HTML?", "What is CSS?", "What is a variable?", "What is a function?",
            "What is a loop?", "What is an if statement?", "What is an array?",
            "What is a string?", "What is an integer?", "What is a boolean?",
            "What is object-oriented programming?", "What is a class?", "What is an object?",
            "What is inheritance?", "What is polymorphism?", "What is encapsulation?",
            "What is an algorithm?", "What is a data structure?", "What is a linked list?",
            "What is a binary tree?", "What is a hash table?", "What is a stack?",
            "What is a queue?", "What is recursion?", "What is sorting?",
            "What is searching?", "What is Big O notation?", "What is time complexity?",
            "What is space complexity?", "What is a database?", "What is SQL?",
            "What is machine learning?", "What is artificial intelligence?",
            "What is a neural network?", "What is deep learning?",
            "What is an API?", "What is HTTP?", "What is a server?",
            "What is a client?", "What is the internet?", "What is the World Wide Web?",
            "What is a browser?", "What is a URL?", "What is an IP address?",
            "What is DNS?", "What is encryption?",
            
            # General Knowledge (83)
            "What is democracy?", "What is a republic?", "What is government?",
            "What is law?", "What is justice?", "What is freedom?",
            "What is the United Nations?", "What is NATO?", "What is the European Union?",
            "What is capitalism?", "What is socialism?", "What is communism?",
            "What is economics?", "What is supply and demand?", "What is inflation?",
            "What is GDP?", "What is unemployment?", "What is a recession?",
            "What is money?", "What is currency?", "What is the dollar?",
            "What is the euro?", "What is banking?", "What is interest?",
            "What is a loan?", "What is credit?", "What is debt?",
            "What is investment?", "What is stock?", "What is the stock market?",
            "What is a bond?", "What is real estate?", "What is property?",
            "What is rent?", "What is tax?", "What is income tax?",
            "What is sales tax?", "What is a budget?", "What is savings?",
            "What is insurance?", "What is health insurance?", "What is life insurance?",
            "What is education?", "What is a school?", "What is a university?",
            "What is a degree?", "What is a diploma?", "What is literacy?",
            "What is reading?", "What is writing?", "What is arithmetic?",
            "What is language?", "What is English?", "What is Spanish?",
            "What is French?", "What is German?", "What is Chinese?",
            "What is grammar?", "What is vocabulary?", "What is pronunciation?",
            "What is communication?", "What is art?", "What is music?",
            "What is painting?", "What is sculpture?", "What is literature?",
            "What is poetry?", "What is a novel?", "What is drama?",
            "What is theater?", "What is cinema?", "What is photography?",
            "What is architecture?", "What is design?", "What is fashion?",
            "What is sports?", "What is soccer?", "What is basketball?",
            "What is baseball?", "What is football?", "What is tennis?",
            "What is swimming?", "What is running?", "What is the Olympics?",
            "What is health?", "What is fitness?", "What is exercise?",
            "What is nutrition?",
        ]
        
        # MEDIUM CONFIDENCE (333 examples) - Subjective/Opinion-based
        medium_queries = [
            # Best/Favorite questions (100)
            "What is the best programming language?", "What is the best car?",
            "What is the best phone?", "What is the best laptop?",
            "What is the best operating system?", "What is the best browser?",
            "What is the best food?", "What is the best restaurant?",
            "What is the best movie?", "What is the best TV show?",
            "What is the best book?", "What is the best song?",
            "What is the best album?", "What is the best band?",
            "What is the best singer?", "What is the best actor?",
            "What is the best actress?", "What is the best director?",
            "What is the best game?", "What is the best sport?",
            "What is the best team?", "What is the best player?",
            "What is the best color?", "What is the best season?",
            "What is the best city?", "What is the best country?",
            "What is the best vacation spot?", "What is the best beach?",
            "What is the best mountain?", "What is the best pet?",
            "What is the best animal?", "What is the best dog breed?",
            "What is the best cat breed?", "What is the best pizza topping?",
            "What is the best ice cream flavor?", "What is the best dessert?",
            "What is the best drink?", "What is the best coffee?",
            "What is the best tea?", "What is the best wine?",
            "What is the best beer?", "What is the best breakfast?",
            "What is the best lunch?", "What is the best dinner?",
            "What is the best snack?", "What is the best fruit?",
            "What is the best vegetable?", "What is the best recipe?",
            "What is the best cooking method?", "What is the best cuisine?",
            "What is the best exercise?", "What is the best workout?",
            "What is the best diet?", "What is the best hobby?",
            "What is the best career?", "What is the best job?",
            "What is the best university?", "What is the best major?",
            "What is the best skill?", "What is the best talent?",
            "What is the best invention?", "What is the best technology?",
            "What is the best social media?", "What is the best app?",
            "What is the best website?", "What is the best search engine?",
            "What is the best video game console?", "What is the best smartphone brand?",
            "What is the best camera?", "What is the best headphones?",
            "What is the best speaker?", "What is the best TV?",
            "What is the best streaming service?", "What is the best music service?",
            "What is the best podcast?", "What is the best YouTube channel?",
            "What is the best news source?", "What is the best newspaper?",
            "What is the best magazine?", "What is the best comic?",
            "What is the best superhero?", "What is the best villain?",
            "What is the best video game genre?", "What is the best movie genre?",
            "What is the best music genre?", "What is the best instrument?",
            "What is the best painting?", "What is the best sculpture?",
            "What is the best museum?", "What is the best landmark?",
            "What is the best building?", "What is the best bridge?",
            "What is the best road?", "What is the best transportation?",
            "What is the best airline?", "What is the best hotel?",
            "What is the best brand?", "What is the best company?",
            "What is the best product?", "What is the best service?",
            "What is the best store?", "What is the best mall?",
            "What is the best festival?", "What is the best holiday?",
            
            # Should/Advice questions (100)
            "Should I learn Python or Java?", "Should I buy iPhone or Android?",
            "Should I use Windows or Mac?", "Should I study CS or engineering?",
            "Should I go to college?", "Should I get a master's degree?",
            "Should I get a PhD?", "Should I change careers?",
            "Should I quit my job?", "Should I start a business?",
            "Should I invest in stocks?", "Should I buy a house?",
            "Should I rent or buy?", "Should I move to a new city?",
            "Should I travel?", "Should I learn a new language?",
            "Should I learn to code?", "Should I take online courses?",
            "Should I get certified?", "Should I network more?",
            "Should I work from home?", "Should I get a remote job?",
            "Should I freelance?", "Should I be an entrepreneur?",
            "Should I save or invest?", "Should I pay off debt first?",
            "Should I get a credit card?", "Should I lease or buy a car?",
            "Should I buy new or used?", "Should I get car insurance?",
            "Should I get health insurance?", "Should I get life insurance?",
            "Should I exercise daily?", "Should I go vegan?",
            "Should I eat organic?", "Should I take vitamins?",
            "Should I meditate?", "Should I do yoga?",
            "Should I join a gym?", "Should I hire a personal trainer?",
            "Should I see a therapist?", "Should I see a doctor?",
            "Should I get married?", "Should I have kids?",
            "Should I adopt a pet?", "Should I get a dog or cat?",
            "Should I redecorate my home?", "Should I renovate?",
            "Should I install solar panels?", "Should I compost?",
            "Should I recycle?", "Should I go green?",
            "Should I volunteer?", "Should I donate to charity?",
            "Should I vote?", "Should I run for office?",
            "Should I protest?", "Should I sign petitions?",
            "Should I read more books?", "Should I watch less TV?",
            "Should I quit social media?", "Should I limit screen time?",
            "Should I get a hobby?", "Should I learn an instrument?",
            "Should I take art classes?", "Should I write a book?",
            "Should I start a blog?", "Should I create content?",
            "Should I start a podcast?", "Should I make YouTube videos?",
            "Should I become an influencer?", "Should I build a personal brand?",
            "Should I network on LinkedIn?", "Should I update my resume?",
            "Should I change my appearance?", "Should I get a haircut?",
            "Should I dress differently?", "Should I lose weight?",
            "Should I build muscle?", "Should I train for a marathon?",
            "Should I compete in sports?", "Should I coach?",
            "Should I mentor someone?", "Should I find a mentor?",
            "Should I ask for a raise?", "Should I negotiate salary?",
            "Should I switch teams?", "Should I take on more responsibility?",
            "Should I lead a project?", "Should I speak at conferences?",
            "Should I publish research?", "Should I patent my invention?",
            "Should I start a startup?", "Should I seek funding?",
            "Should I bootstrap?", "Should I pivot?",
            "Should I scale my business?", "Should I hire employees?",
            "Should I outsource?", "Should I automate?",
            "Should I expand internationally?", "Should I diversify?",
            "Should I specialize?", "Should I niche down?",
            "Should I go broad?", "Should I collaborate?",
            "Should I compete?", "Should I partner up?",
            "Should I merge?", "Should I acquire?",
            
            # Comparison/Which questions (133)
            "Which is better: Python or Java?", "Which is better: iOS or Android?",
            "Which is better: Mac or PC?", "Which is better: Chrome or Firefox?",
            "Which is better: Netflix or Hulu?", "Which is better: Spotify or Apple Music?",
            "Which is better: coffee or tea?", "Which is better: pizza or burgers?",
            "Which is better: cats or dogs?", "Which is better: summer or winter?",
            "Which is better: beach or mountains?", "Which is better: city or countryside?",
            "Which is better: books or movies?", "Which is better: Marvel or DC?",
            "Which is better: Star Wars or Star Trek?", "Which is better: PlayStation or Xbox?",
            "Which is better: Nike or Adidas?", "Which is better: Coca-Cola or Pepsi?",
            "Which is better: McDonald's or Burger King?", "Which is better: Starbucks or Dunkin'?",
            "Which is faster: car or train?", "Which is safer: plane or car?",
            "Which is healthier: water or juice?", "Which is stronger: steel or titanium?",
            "Which is more important: money or happiness?", "Which is more valuable: time or money?",
            "Which is more difficult: math or science?", "Which is more useful: theory or practice?",
            "Which is more creative: art or music?", "Which is more popular: soccer or basketball?",
            "Which country is larger: USA or China?", "Which ocean is deeper: Pacific or Atlantic?",
            "Which mountain is taller: Everest or K2?", "Which river is longer: Nile or Amazon?",
            "Which desert is bigger: Sahara or Arabian?", "Which city is more populated: Tokyo or Delhi?",
            "Which language is easier: Spanish or French?", "Which language is harder: Chinese or Arabic?",
            "Which degree is better: BA or BS?", "Which field pays more: tech or finance?",
            "Which skill is more in demand: coding or design?", "Which job is more stable: government or private?",
            "Which investment is safer: bonds or real estate?", "Which asset appreciates more: gold or stocks?",
            "Which sport is harder: tennis or golf?", "Which workout is better: cardio or weights?",
            "Which diet works better: keto or paleo?", "Which meal is more important: breakfast or dinner?",
            "Which fruit has more vitamin C: orange or lemon?", "Which vegetable is healthier: broccoli or spinach?",
            "Which protein is better: chicken or fish?", "Which carb is healthier: rice or quinoa?",
            "Which oil is healthier: olive or coconut?", "Which sweetener is better: honey or sugar?",
            "Which drink is healthier: water or milk?", "Which snack is better: nuts or fruit?",
            "Which exercise burns more calories: running or swimming?", "Which activity is more relaxing: reading or meditation?",
            "Which hobby is more rewarding: gardening or painting?", "Which skill is easier to learn: guitar or piano?",
            "Which instrument is more versatile: violin or cello?", "Which genre is more popular: pop or rock?",
            "Which era had better music: 80s or 90s?", "Which decade was better: 90s or 2000s?",
            "Which generation is better: millennials or Gen Z?", "Which social norm is outdated: dress codes or curfews?",
            "Which technology changed the world more: internet or smartphone?", "Which invention was more important: wheel or fire?",
            "Which discovery was bigger: electricity or antibiotics?", "Which revolution was more impactful: industrial or digital?",
            "Which war was worse: WW1 or WW2?", "Which empire was greater: Roman or British?",
            "Which civilization was more advanced: Egyptian or Greek?", "Which philosopher was wiser: Socrates or Aristotle?",
            "Which scientist was smarter: Einstein or Newton?", "Which artist was better: Picasso or Van Gogh?",
            "Which writer was greater: Shakespeare or Dickens?", "Which poet was better: Frost or Dickinson?",
            "Which composer was better: Bach or Mozart?", "Which director was better: Spielberg or Scorsese?",
            "Which actor was better: De Niro or Pacino?", "Which athlete was greater: Jordan or LeBron?",
            "Which team is better: Lakers or Celtics?", "Which league is better: NBA or NFL?",
            "Which championship is harder: Super Bowl or World Cup?", "Which tournament is bigger: Olympics or World Cup?",
            "Which medal is more prestigious: gold or Nobel Prize?", "Which award is bigger: Oscar or Emmy?",
            "Which honor is greater: knighthood or presidential medal?", "Which title is higher: CEO or president?",
            "Which role is more important: manager or leader?", "Which position pays more: doctor or lawyer?",
            "Which profession is harder: surgeon or pilot?", "Which job is more stressful: teacher or nurse?",
            "Which career is more fulfilling: artist or scientist?", "Which path is better: corporate or startup?",
            "Which work style is better: remote or office?", "Which schedule is better: 9-5 or flexible?",
            "Which benefit is more valuable: salary or equity?", "Which perk is better: vacation or bonus?",
            "Which culture is better: work-life balance or hustle?", "Which leadership style is better: autocratic or democratic?",
            "Which management approach works better: micromanagement or autonomy?", "Which motivation works better: carrot or stick?",
            "Which feedback is more helpful: positive or constructive?", "Which learning style is better: visual or auditory?",
            "Which teaching method is better: lecture or discussion?", "Which education system is better: American or European?",
            "Which degree is more respected: Ivy League or state school?", "Which certification is more valuable: AWS or Azure?",
            "Which skill is more transferable: communication or technical?", "Which trait is more important: intelligence or perseverance?",
            "Which quality is better: confidence or humility?", "Which virtue is greater: honesty or kindness?",
            "Which emotion is stronger: love or fear?", "Which feeling is worse: regret or guilt?",
            "Which sense is more important: sight or hearing?", "Which organ is more vital: heart or brain?",
            "Which body part heals faster: skin or bone?", "Which system is more complex: nervous or circulatory?",
            "Which nutrient is more essential: protein or carbs?", "Which vitamin is more important: D or C?",
            "Which mineral is more critical: iron or calcium?", "Which element is more abundant: oxygen or carbon?",
            "Which gas is more important: oxygen or nitrogen?", "Which metal is more valuable: gold or platinum?",
            "Which resource is scarcer: oil or water?", "Which energy is cleaner: solar or wind?",
            "Which power source is better: nuclear or renewable?", "Which fuel is better: electric or hydrogen?",
            "Which vehicle is greener: hybrid or electric?", "Which material is stronger: carbon fiber or steel?",
            "Which building material is better: wood or concrete?", "Which insulation is better: fiberglass or foam?",
            "Which roofing is better: shingles or metal?", "Which flooring is better: hardwood or tile?",
            "Which paint finish is better: matte or gloss?", "Which lighting is better: LED or incandescent?",
            "Which appliance uses more energy: fridge or AC?", "Which device lasts longer: phone or laptop?",
        ]
        
        # LOW CONFIDENCE (334 examples) - Personal/Temporal/Speculative
        low_queries = [
            # Personal information (100)
            "What is my name?", "What is my address?", "What is my phone number?",
            "What is my email?", "What is my age?", "What is my birthday?",
            "What is my height?", "What is my weight?", "What is my eye color?",
            "What is my hair color?", "What is my blood type?", "What is my SSN?",
            "What is my credit card number?", "What is my bank account?",
            "What is my password?", "What is my PIN?", "What is my driver's license?",
            "What is my passport number?", "What is my ID number?",
            "What is my medical history?", "What are my allergies?",
            "What medications am I taking?", "What is my diagnosis?",
            "What is my blood pressure?", "What is my cholesterol?",
            "What is my family?", "Who are my parents?", "Who are my siblings?",
            "Who are my children?", "Who is my spouse?", "Who are my relatives?",
            "Where do I live?", "Where do I work?", "Where did I go to school?",
            "What is my job?", "What is my salary?", "What is my income?",
            "What are my expenses?", "What is my net worth?", "What are my assets?",
            "What are my liabilities?", "What are my debts?", "What is my credit score?",
            "What are my investments?", "What stocks do I own?",
            "What is my portfolio?", "What is my 401k balance?",
            "What are my savings?", "What is in my bank account?",
            "What did I buy?", "What did I order?", "What did I purchase?",
            "What is my shopping history?", "What is my browsing history?",
            "What websites do I visit?", "What apps do I use?",
            "What is my location?", "Where am I?", "Where have I been?",
            "What is my schedule?", "What are my appointments?",
            "What is my calendar?", "What are my meetings?",
            "What are my tasks?", "What is my to-do list?",
            "What are my goals?", "What are my plans?", "What are my dreams?",
            "What are my fears?", "What are my secrets?", "What am I thinking?",
            "What do I like?", "What do I dislike?", "What are my preferences?",
            "What are my hobbies?", "What are my interests?",
            "What is my favorite color?", "What is my favorite food?",
            "What is my favorite movie?", "What is my favorite song?",
            "What is my favorite book?", "What is my favorite sport?",
            "Who are my friends?", "Who do I know?", "Who do I follow?",
            "Who follows me?", "What is my social media?",
            "What are my posts?", "What are my photos?", "What are my videos?",
            "What are my messages?", "What are my emails?", "What are my calls?",
            "What is my search history?", "What have I searched for?",
            "What have I downloaded?", "What files do I have?",
            "What is on my computer?", "What is on my phone?",
            "What apps have I installed?", "What games do I play?",
            "What music do I listen to?", "What shows do I watch?",
            "What podcasts do I listen to?", "What news do I read?",
            
            # Future predictions (117)
            "What will happen tomorrow?", "What will happen next week?",
            "What will happen next month?", "What will happen next year?",
            "What will happen in 10 years?", "What will happen in the future?",
            "What will I do tomorrow?", "What will I do next?",
            "Where will I be next year?", "Where will I go?",
            "What will I become?", "What will my future be?",
            "Will I be successful?", "Will I be happy?", "Will I be rich?",
            "Will I be famous?", "Will I find love?", "Will I get married?",
            "Will I have children?", "How many kids will I have?",
            "When will I die?", "How long will I live?",
            "What is my destiny?", "What is my fate?", "What is my fortune?",
            "Will I win the lottery?", "Will I get lucky?",
            "Will I pass the exam?", "Will I get the job?",
            "Will I get promoted?", "Will I get fired?",
            "Will I get accepted?", "Will I get rejected?",
            "What will the weather be tomorrow?", "Will it rain tomorrow?",
            "Will it snow?", "Will there be a storm?",
            "What will the temperature be?", "Will it be hot?", "Will it be cold?",
            "What will traffic be like?", "Will there be delays?",
            "Will my flight be on time?", "Will my train be late?",
            "What will stock prices be?", "Will the market crash?",
            "Will stocks go up?", "Will stocks go down?",
            "What will Bitcoin be worth?", "Will crypto crash?",
            "Will real estate prices rise?", "Will home prices fall?",
            "What will interest rates be?", "Will rates go up?",
            "Will there be inflation?", "Will there be recession?",
            "What will the economy be like?", "Will unemployment rise?",
            "What will gas prices be?", "Will oil prices increase?",
            "What will gold be worth?", "Will gold go up?",
            "Who will win the election?", "Who will be president?",
            "Who will win the game?", "Who will win the championship?",
            "Who will win the Super Bowl?", "Who will win the World Cup?",
            "Who will win the World Series?", "Who will win the NBA finals?",
            "What team will win?", "What will the score be?",
            "Who will win the race?", "Who will win the competition?",
            "Who will win the contest?", "Who will win the prize?",
            "Who will win the award?", "Who will win the Oscar?",
            "Who will win the Grammy?", "Who will win the Emmy?",
            "Who will win the Nobel Prize?", "What movie will win?",
            "What song will be #1?", "What will trend?",
            "What will go viral?", "What will be popular?",
            "What will be the next big thing?", "What technology will emerge?",
            "What will be invented next?", "When will we cure cancer?",
            "When will we go to Mars?", "Will there be flying cars?",
            "Will AI take over?", "Will robots replace humans?",
            "Will there be World War 3?", "Will there be a nuclear war?",
            "Will climate change destroy us?", "Will the world end?",
            "When will the world end?", "Will humans go extinct?",
            "Will there be an apocalypse?", "Will there be a pandemic?",
            "Will there be another COVID?", "Will there be a cure?",
            "What will happen to Earth?", "Will the sun explode?",
            "When will the sun die?", "Will the universe end?",
            "What will happen to humanity?", "Will we colonize space?",
            "Will we discover aliens?", "Are there aliens?",
            "Will we make contact?", "Will aliens invade?",
            "What will aliens look like?", "Where are the aliens?",
            "Will time travel be possible?", "Can we travel faster than light?",
            "Will we achieve immortality?", "Can we live forever?",
            "Will we clone humans?", "Will we edit genes?",
            "What will the next iPhone be like?", "When is the new iPhone?",
            "What will Apple announce?", "What will Tesla release?",
            "What will happen to Twitter?", "What will Facebook do?",
            "What will Google launch?", "What will Amazon sell?",
            "What startup will succeed?", "What company will fail?",
            "Will this business work?", "Will my startup succeed?",
            "Should I invest in this?", "Will this stock go up?",
            "Will this crypto moon?", "Should I buy now?",
            "Should I sell now?", "Should I hold?",
            
            # Speculative/Unknowable (117)
            "What is the meaning of life?", "Why do we exist?",
            "What happens after death?", "Is there an afterlife?",
            "Is there a God?", "Does God exist?", "What is God?",
            "Is there heaven?", "Is there hell?", "Is there reincarnation?",
            "Do ghosts exist?", "Are ghosts real?", "Do spirits exist?",
            "Is magic real?", "Do witches exist?", "Do vampires exist?",
            "Do werewolves exist?", "Do monsters exist?",
            "Is Bigfoot real?", "Does the Loch Ness monster exist?",
            "Are UFOs real?", "Do aliens exist?", "Have aliens visited Earth?",
            "Is Area 51 hiding aliens?", "What is in Area 51?",
            "Did aliens build the pyramids?", "Who built Stonehenge?",
            "What is the Bermuda Triangle?", "Why do ships disappear?",
            "Is Atlantis real?", "Did Atlantis exist?", "Where is Atlantis?",
            "Is the Illuminati real?", "Do secret societies exist?",
            "Is the government hiding things?", "What are they hiding?",
            "Are conspiracy theories true?", "Is the moon landing fake?",
            "Is the Earth flat?", "Is climate change real?",
            "Are vaccines dangerous?", "Do vaccines cause autism?",
            "Is 5G dangerous?", "Does 5G cause cancer?",
            "Is the Mandela Effect real?", "Are we in a simulation?",
            "Is the matrix real?", "Are we living in a computer?",
            "Is reality an illusion?", "What is consciousness?",
            "Do we have free will?", "Is destiny real?",
            "Is karma real?", "Do wishes come true?",
            "Does manifestation work?", "Can thoughts create reality?",
            "Is the law of attraction real?", "Can you attract wealth?",
            "Can you predict the future?", "Can psychics read minds?",
            "Is astrology real?", "Do horoscopes work?",
            "Does my zodiac sign matter?", "What will my horoscope say?",
            "Can tarot cards predict the future?", "Do crystals have powers?",
            "Does meditation give superpowers?", "Can you read auras?",
            "Is telepathy real?", "Can people communicate with thoughts?",
            "Is telekinesis possible?", "Can you move objects with your mind?",
            "Are dreams real?", "What do dreams mean?",
            "Can dreams predict the future?", "Why do we dream?",
            "What is déjà vu?", "Why does déjà vu happen?",
            "What is intuition?", "Should I trust my gut?",
            "Is there a sixth sense?", "Do I have psychic abilities?",
            "Can animals talk?", "Do animals have souls?",
            "Do plants have feelings?", "Can plants think?",
            "Is water conscious?", "Do objects have consciousness?",
            "What is dark matter?", "What is dark energy?",
            "What is inside a black hole?", "What happens in a black hole?",
            "What is beyond the universe?", "What is outside space?",
            "Was there something before the Big Bang?", "What caused the Big Bang?",
            "How did the universe begin?", "How will the universe end?",
            "Are there parallel universes?", "Do alternate realities exist?",
            "Is time real?", "What is time?", "Can time be stopped?",
            "Can you go back in time?", "Is time travel possible?",
            "What would happen if I went back in time?",
            "What would happen if I changed the past?",
            "Can you change fate?", "Is the future predetermined?",
            "What is my purpose?", "Why was I born?",
            "What should I do with my life?", "What is my calling?",
            "What is my passion?", "What makes me happy?",
            "How do I find happiness?", "What is true happiness?",
            "What is love?", "Is love real?", "Does true love exist?",
            "Is there such thing as soulmates?", "Who is my soulmate?",
            "Will I find my soulmate?", "When will I meet the one?",
            "Who am I meant to be with?", "Is this person right for me?",
            "Should I trust this person?", "Is this person lying?",
            "What are they thinking?", "Do they like me?",
            "Do they love me?", "Are they cheating?",
            "Should I forgive them?", "Should I give them another chance?",
            "What should I say?", "What should I do?",
            "Am I making the right decision?", "Is this the right choice?",
            "What is the best decision?", "What should I choose?",
            "Which path should I take?", "What is my destiny?",
        ]
        
        # Ensure we have exactly the right counts
        high_queries = high_queries[:333]
        medium_queries = medium_queries[:333]
        low_queries = low_queries[:334]
        
        print(f"Query counts: High={len(high_queries)}, Medium={len(medium_queries)}, Low={len(low_queries)}")
        
        # Combine all queries with labels
        all_queries = high_queries + medium_queries + low_queries
        all_labels = [0.9] * 333 + [0.6] * 333 + [0.1] * 334
        
        assert len(all_queries) == 1000
        assert len(all_labels) == 1000
        
        # Extract features
        print("\nExtracting features from 1000 queries...")
        hidden_states = []
        ref_embeddings = []
        
        for query in tqdm(all_queries):
            hidden = self._extract_hidden_state(query)
            ref_emb = self._get_reference_embedding(query)
            hidden_states.append(hidden)
            ref_embeddings.append(ref_emb)
        
        return {
            'queries': all_queries,
            'hidden_states': hidden_states,
            'reference_embeddings': ref_embeddings,
            'labels': all_labels
        }
    
    def _extract_hidden_state(self, query: str) -> torch.Tensor:
        """Extract final hidden state from LLM."""
        inputs = self.tokenizer(
            query,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=512
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(
                **inputs,
                output_hidden_states=True,
                return_dict=True
            )
        
        final_hidden = outputs.hidden_states[-1][:, -1, :].cpu()
        return final_hidden.squeeze(0)
    
    def _get_reference_embedding(self, query: str) -> torch.Tensor:
        """Get reference embedding from Sentence-BERT."""
        with torch.no_grad():
            embedding = self.reference_model.encode(
                query,
                convert_to_tensor=True,
                device=self.device
            )
        return embedding.cpu()
    
    def save_dataset(self, output_path='data_balanced_1k/test_data.pt'):
        """Create and save the balanced test dataset."""
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        dataset = self.create_balanced_dataset()
        
        torch.save(dataset, output_path)
        
        print(f"\n✓ Saved balanced test dataset: {output_path}")
        print(f"  Total: {len(dataset['queries'])} examples")
        print(f"  High confidence: 333 examples (33.3%)")
        print(f"  Medium confidence: 333 examples (33.3%)")
        print(f"  Low confidence: 334 examples (33.4%)")
        print("="*80)


if __name__ == "__main__":
    print("="*80)
    print("CREATING BALANCED 1000-SAMPLE TEST DATASET")
    print("="*80)
    
    generator = BalancedTestDataGenerator()
    generator.save_dataset()
    
    print("\nDataset ready for evaluation!")
    print("="*80)
