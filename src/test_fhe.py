from fhe_utils import create_context, encrypt_vector, decrypt_vector

# Create encryption context
context = create_context()

# Example vector
sample_vector = [1.5, 2.3, 3.7, 4.2]

# Encrypt
encrypted = encrypt_vector(context, sample_vector)
print("Encrypted vector created")

# Decrypt
decrypted = decrypt_vector(encrypted)
print("Decrypted vector:", decrypted)