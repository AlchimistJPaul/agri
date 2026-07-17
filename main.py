import os
import pandas as pd
from pathlib import Path
from sfm_processor import SFMProcessor
from metadata_extractor import MetadataExtractor


def main():
    # --- 1. Configuration des chemins ---
    # Remplacez ces chemins par vos dossiers réels
    image_dir = "E:\mission_RVB"
    output_dir = "E:\mission"

    print(" Initialisation du projet de reconstruction 3D...")


    # --- 2. Étape de préparation : Extraction des métadonnées ---
    # On extrait d'abord le GPS pour le passer au processeur
    print("\n--- ÉTAPE 1 : Extraction des métadonnées GPS ---")
    extractor = MetadataExtractor()
    metadata_path = Path(output_dir) / "metadata.csv"

    # Assurer que le dossier de sortie existe
    os.makedirs(output_dir, exist_ok=True)

    try:
        metadata_df = extractor.process_image_folder(image_dir, str(metadata_path))
        print(f" Métadonnées extraites : {len(metadata_df)} images localisées.")
    except Exception as e:
        print(f" Erreur lors de l'extraction des métadonnées : {e}")
        metadata_df = None

    # --- 3. Étape SfM : Reconstruction 3D ---
    print("\n--- ÉTAPE 2 : Traitement Structure from Motion (SfM) ---")
    processor = SFMProcessor(
        image_dir=image_dir,
        output_dir=output_dir,
        metadata_df=metadata_df
    )
    # Dans votre script principal, après l'alignement


    # Exécution du pipeline complet
    # (Validation -> Database -> SIFT -> Matching -> Reconstruction -> Alignement GPS)
    success = processor.run_sfm()

    if success:
        # --- 4. Analyse des résultats ---
        processor.reconstruction.export_PLY("mon_modele_georef.ply")
        stats = processor.get_reconstruction_stats()
        dims = processor.calculate_model_stats()
        processor.generate_report(dims)
        print("\n--- RÉSULTATS DE LA RECONSTRUCTION ---")
        print(f" Images intégrées au modèle : {stats.get('nombre_images')}")
        print(f" Points 3D générés (Sparse) : {stats.get('nombre_points_3d')}")

        # --- 5. Export/Visualisation (Optionnel) ---
        print("\n Génération de la visualisation...")
        try:
            processor.visualize_points_3d()
            processor.verify_georeferencing_accuracy()
            processor.export_ply("resultat_final.ply")
            processor.reconstruction.export_PLY("mon_modele_georef.ply")
        except Exception as e:
            print(f" Visualisation impossible (interface graphique non disponible) : {e}")

        print(f"\n Les fichiers COLMAP (sparse) se trouvent dans : {output_dir}/sparse")
    else:
        print("\n Échec du pipeline SfM. Vérifiez la qualité ou le recouvrement des images.")


         



if __name__ == "__main__":
    main()