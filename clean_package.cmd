@echo off
set src=src
set repinfo=jefraudai.egg-info
:: Affiche l'argument passé au script
echo \nArgument : %1 >> logs/log-echo.txt
:: Affiche le répertoire courant d'exécution
echo Répertoire courant : %CD%  >> logs/log-echo.txt
:: Si l'argument est "clean", effectuer le nettoyage des anciens fichiers

:: Affiche le répertoire courant d'exécution
echo Répertoire courant arg clean : %CD% 
echo Nettoyage des anciens fichiers...

:: Vérifier si le répertoire "build" existe et le supprimer si c'est le cas
if exist "build" (
rmdir /S /Q "build"  :: Supprime le répertoire 'build' et son contenu
echo "Répertoire 'build' supprimé"
) else (
 echo "Répertoire 'build' non trouvé"
)

:: Vérifier si le répertoire "%repinfo%" existe et le supprimer si c'est le cas
if exist "%src%\%repinfo%" (
rmdir /S /Q "%src%\%repinfo%"  :: Supprime le répertoire '%repinfo%' et son contenu
  echo "Répertoire '%repinfo%' supprimé"
) else (
        echo "Répertoire '%repinfo%o' non trouvé"
)

:: Vérifier si le répertoire "dist" existe et le supprimer si c'est le cas
if exist "dist" (
        rmdir /S /Q "dist"  :: Supprime le répertoire 'dist' et son contenu
        echo "Répertoire 'dist' supprimé"
    ) else (
        echo "Répertoire 'dist' non trouvé"
    )


:: Si l'argument est "package", exécuter la construction du package Python

      
    :: Affiche le répertoire courant d'exécution
	echo Répertoire courant arg package : %CD%
    echo "Création du package Python"

    :: Afficher un message de début de construction
    echo Construction du package...
    
    :: Exécuter la commande Python pour créer le package
    :: python ..\setup.py bdist_wheel
    python -m build --wheel
    echo fin d'execution courant arg package : %CD%
    :: Afficher les fichiers créés dans le répertoire 'dist/'
    :: Affiche le contenu du répertoire 'dist'
    setlocal enabledelayedexpansion
	echo Copie et renommage des fichiers .whl en .zip
	
	for %%f in (dist\*.whl) do ( 
	    REM Extraire le nom sans extension
	    set filename=%%~nf
	
	    REM Remplacer -py3-none-any
	    set new_filename=!filename:-py3-none-any=!.zip
	
	    REM Copier au lieu de renommer
	    echo Copie de "%%f" vers "dist\!new_filename!"
	    copy "%%f" "dist\!new_filename!" >nul
	)
	
    REM Copier les jobs pour l'execution
    echo Copier les jobs pour l'execution
    rem xcopy /E /Y /I src\jobs dist\jobs
    rem copy .\dist\fraud_detection-0.1.0-py3-none-any.whl .\Services\consumer\
    

