import tenseal as ts


def create_context():
    """
    Create CKKS encryption context
    """
    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=8192,
        coeff_mod_bit_sizes=[60, 40, 40, 60]
    )

    context.generate_galois_keys()
    context.global_scale = 2**40

    return context


def encrypt_vector(context, vector):
    """
    Encrypt a numerical vector
    """
    encrypted_vector = ts.ckks_vector(context, vector)
    return encrypted_vector


def decrypt_vector(encrypted_vector):
    """
    Decrypt encrypted vector
    """
    decrypted_vector = encrypted_vector.decrypt()
    return decrypted_vector