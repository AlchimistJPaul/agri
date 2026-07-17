# main_drone.py
from photogrammetry_pipeline import PhotogrammetryPipeline
import argparse
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Pipeline Photogrammétrie Drone (COLMAP + OpenMVS CPU)"
    )

    parser.add_argument(
        "--image_dir",
        required=True,
        help="Dossier contenant les images drone"
    )
    parser.add_argument(
        "--output_dir",
        default="output_drone",
        help="Dossier de sortie"
    )
    parser.add_argument(
        "--ortho_res",
        type=float,
        default=0.005,
        help="Résolution orthophoto (m/pixel)"
    )
    parser.add_argument(
        "--dem_res",
        type=float,
        default=0.10,
        help="Résolution DEM (m/pixel)"
    )
    parser.add_argument(
        "--crs",
        default="EPSG:32631",
        help="Code EPSG de projection (ex: EPSG:32631)"
    )
    parser.add_argument(
        "--no-viz",
        action="store_true",
        help="Désactiver la visualisation 3D du nuage SfM"
    )

    args = parser.parse_args()

    # --------------------------------------------------
    # Initialisation du pipeline
    # --------------------------------------------------
    pipeline = PhotogrammetryPipeline(
        image_dir=args.image_dir,
        output_base_dir=args.output_dir
    )

    # --------------------------------------------------
    # Exécution du pipeline
    # --------------------------------------------------
    try:
        success = pipeline.run_full_pipeline_drone(
            ortho_res=args.ortho_res,
            dem_res=args.dem_res,
            crs=args.crs
        )
    except Exception as e:
        print(f"\n❌ Erreur critique lors du pipeline : {e}")
        sys.exit(1)

    if not success:
        print("\n❌ Pipeline interrompu.")
        sys.exit(1)

    # --------------------------------------------------
    # Résumé final
    # --------------------------------------------------
    print("\n📦 RÉSULTATS DRONE")
    print("=" * 40)
    print(f"Dossier résultats : {args.output_dir}")
    print("Produits générés :")
    print("   - sfm_drone/sparse/0 (SfM COLMAP)")
    print("   - openmvs/scene_dense.ply (MVS OpenMVS CPU)")
    print("   - ortho/orthophoto.tif")
    print("   - ortho/dem.tif")

    # --------------------------------------------------
    # Visualisation du nuage Sparse (léger et fiable)
    # --------------------------------------------------
    if not args.no_viz and pipeline.sfm_processor:
        if pipeline.sfm_processor.reconstruction:
            print("\n🔍 Visualisation du nuage Sparse SfM...")
            try:
                pipeline.sfm_processor.visualize_points_3d()
            except Exception as e:
                print(f"⚠️ Visualisation indisponible : {e}")


if __name__ == "__main__":
    main()
