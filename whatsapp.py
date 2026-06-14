import os
from dotenv import load_dotenv
from twilio.rest import Client

# 1. Load environment variables from your .env file
load_dotenv()

# 2. Retrieve your Twilio credentials
# Replace these with the exact variable names you used in your .env file
account_sid = os.getenv('account_sid')
auth_token = os.getenv('auth_token')

# 3. Initialize the Twilio client
client = Client(account_sid, auth_token)

# 4. Send a WhatsApp message
def send_whatsapp_message(to_number, text_body):
    message = client.messages.create(
        # The 'from_' number must be your Twilio approved WhatsApp number 
        # or the Twilio Sandbox number (e.g., whatsapp:+14155238886)
        from_='whatsapp:+14155238886', 
        
        # The recipient's number (must include country code, e.g., +1234567890)
        to=f'whatsapp:{to_number}',
        
        body=text_body
    )
    
    print(f"Message sent successfully! Message SID: {message.sid}")
    return message.sid

# Example usage:
if __name__ == "__main__":
    # You can set a recipient number or run a quick test
    target_number = os.getenv("TEST_WHATSAPP_NUMBER", "+1234567890")
    send_whatsapp_message(target_number, 'Hello there! This is a test message from FarAway Support.')

